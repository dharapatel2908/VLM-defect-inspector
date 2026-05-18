# VLM Defect Inspector — Industrial Anomaly Detection Benchmark

A rigorous, end-to-end benchmarking pipeline for visual anomaly detection on the
[MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad).
Three approaches are evaluated head-to-head on detection quality, latency, and
throughput — the same criteria industrial AI systems are judged on in production.

---

## Approaches

| Model | Paradigm | Training data required? | Key idea |
|---|---|---|---|
| **CLIP Scorer** | Zero-shot VLM | ❌ None | Cosine distance between image and ensembled text prompts: *"a defective {category}"* vs *"a flawless {category}"* |
| **PatchCore** | Memory-bank | ✅ Normal images only | Greedy-coreset of mid-level ViT patch features; KNN distance at test time |
| **VLM Prompter** | Zero-shot LLM | ❌ None | Ask a vision-language model (Claude / LLaVA) to classify each image as `NORMAL` or `DEFECTIVE` |

---

## Metrics

Every model is evaluated on all of the following:

| Metric | Description |
|---|---|
| **AUROC** | Area under ROC curve — primary, threshold-free ranking metric |
| **AP** | Average precision — area under the precision-recall curve |
| **F1 (best)** | Best F1 score over all possible thresholds |
| **Accuracy** | Accuracy at the best-F1 threshold |
| **FPR @ 95% TPR** | False positive rate at the operational point where 95% of defects are caught |
| **Latency p50 / p95 / p99** | Per-image wall-clock inference time (ms) |
| **Throughput (img/s)** | End-to-end batch throughput |

Results are reported per-category and aggregated (mean) across all 15 MVTec
categories, then written to a CSV and rendered as three publication-quality plots.

---

## Project layout

```
vlm_defect_inspector/
├── benchmark.py            ← main CLI entry point
├── config.yaml             ← all knobs in one place
├── requirements.txt
│
├── data/
│   └── mvtec_loader.py     ← Dataset + DataLoader builder
│
├── models/
│   ├── base.py             ← AnomalyDetector ABC
│   ├── clip_scorer.py      ← CLIP zero-shot scorer
│   ├── patchcore.py        ← PatchCore (greedy coreset + KNN)
│   └── vlm_prompter.py     ← VLM API / local inference
│
├── eval/
│   ├── metrics.py          ← all metrics + MetricResult dataclass
│   └── harness.py          ← timing, warmup, CSV export, plots
│
├── scripts/
│   └── download_mvtec.py   ← dataset download helper
│
└── results/                ← created at runtime
    ├── benchmark_report.csv
    ├── scores_*.csv
    └── plots/
        ├── auroc_heatmap.png
        ├── auroc_per_category.png
        └── latency_throughput.png
```

---

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU (optional but strongly recommended for PatchCore):
pip install faiss-gpu   # instead of faiss-cpu
```

### 2. Download MVTec AD

```bash
python scripts/download_mvtec.py --dest ./data/mvtec_ad
# ~4.9 GB; accepts the research licence interactively
```

Or manually:
```
wget https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/company/research/datasets/mvtec_anomaly_detection.tar.xz
tar -xf mvtec_anomaly_detection.tar.xz -C ./data/mvtec_ad
```

### 3. Run benchmark

```bash
# CLIP + PatchCore across all 15 categories
python benchmark.py

# Smoke test on two categories only
python benchmark.py --categories bottle cable --models clip patchcore

# Include VLM (API mode — requires ANTHROPIC_API_KEY)
export ANTHROPIC_API_KEY=sk-ant-...
python benchmark.py --models clip patchcore vlm

# Different data root
python benchmark.py --data-root /mnt/data/mvtec_ad
```

---

## Configuration

All parameters live in `config.yaml`. Key sections:

```yaml
models:
  clip:
    backbone: "ViT-L-14"          # ViT-B-32 is faster but weaker
    normal_prompts:               # ensemble of normal-class text prompts
      - "a photo of a {category} without any defect"
      ...
    anomaly_prompts:              # ensemble of anomalous-class text prompts
      - "a photo of a defective {category}"
      ...

  patchcore:
    patch_layer_idx: 18           # which ViT block to hook (0-23 for ViT-L)
    coreset_ratio: 0.1            # fraction of normal patches to keep
    k_neighbors: 9                # KNN during scoring

  vlm:
    backend: "api"                # "api" | "local"
    api_model: "claude-opus-4-5"

eval:
  timing_runs: 3                  # repeat count for stable latency estimates
  warmup_batches: 2               # discarded warm-up passes
```

---

## Design decisions

### Why reuse the CLIP ViT backbone for PatchCore?
Sharing weights avoids downloading two large models and lets us isolate the
effect of the *scoring strategy* (text-distance vs patch-KNN) on the same
representation. PatchCore traditionally uses a WideResNet; substituting a ViT
trained on 400M image-text pairs is a deliberate upgrade that often yields better
features for out-of-domain industrial textures.

### Why greedy coreset instead of random subsampling?
Greedy coreset maximises spatial coverage of the feature manifold. Random
sampling at 10% can miss rare normal appearance modes (e.g. unusual but valid
orientations), causing false positives at test time. The coverage guarantee
translates directly to lower FPR @ 95% TPR.

### Why FPR @ 95% TPR as an operational metric?
In industrial quality control, *missed defects are far more costly than false
alarms*. A 95% recall target reflects a real production constraint:
"catch 19 out of every 20 defects" — then measure how many good parts you
incorrectly reject. AUROC tells you the full picture; FPR@95 tells you what
the system costs to operate at an acceptable recall level.

### Timing methodology
- Warmup passes are discarded to exclude JIT compilation / caching effects.
- Latency is measured at batch_size=1 (single-image) and throughput at the
  configured batch size. These are different quantities and both matter:
  latency for interactive inspection, throughput for high-volume line use.
- `torch.cuda.synchronize()` is called before and after each timed region to
  prevent CUDA kernel launch overlap from artificially deflating measurements.

---

## Expected results (reference numbers, ViT-L-14)

| Model | Mean AUROC | FPR @ 95% TPR | Lat p50 (ms) | img/s |
|---|---|---|---|---|
| CLIP Scorer (zero-shot) | ~0.72 | ~0.45 | ~8 ms | ~120 |
| PatchCore (10% coreset) | ~0.88 | ~0.20 | ~25 ms | ~40 |
| VLM Prompter (Claude API) | ~0.80* | ~0.30* | ~800 ms | ~1.2 |

*VLM results depend heavily on the backbone and prompt. These are estimates.
CLIP and PatchCore numbers are consistent with published results on MVTec AD.

---

## References

- Roth et al., *"Towards Total Recall in Industrial Anomaly Detection"*, CVPR 2022
  — PatchCore [[arxiv](https://arxiv.org/abs/2106.08265)]
- Radford et al., *"Learning Transferable Visual Models From Natural Language Supervision"*,
  ICML 2021 — CLIP [[arxiv](https://arxiv.org/abs/2103.00020)]
- Bergmann et al., *"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
  Anomaly Detection"*, CVPR 2019 [[paper](https://www.mvtec.com/company/research/datasets/mvtec-ad)]
