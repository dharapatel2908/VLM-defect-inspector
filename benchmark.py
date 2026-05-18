#!/usr/bin/env python3
"""
benchmark.py
────────────
Main entry point for the VLM Defect Inspector benchmarking pipeline.

Usage examples
--------------
# Full benchmark across all 15 MVTec categories
python benchmark.py

# Quick smoke test on 2 categories with only CLIP
python benchmark.py --categories bottle cable --models clip

# All models including VLM (requires API key or local GPU)
python benchmark.py --models clip patchcore vlm

# Custom config
python benchmark.py --config path/to/my_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="VLM Defect Inspector — Benchmarking Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--config", default="config.yaml",
        help="Path to YAML config file (default: config.yaml)"
    )
    p.add_argument(
        "--categories", nargs="+", default=None,
        help="Override config: subset of MVTec categories to evaluate"
    )
    p.add_argument(
        "--models", nargs="+",
        choices=["clip", "patchcore", "vlm"],
        default=None,
        help="Override config: which models to enable"
    )
    p.add_argument(
        "--output-dir", default=None,
        help="Override config: where to write results"
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Skip generating matplotlib / seaborn plots"
    )
    p.add_argument(
        "--data-root", default=None,
        help="Override config: path to the MVTec AD dataset root"
    )
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_models(cfg: dict, model_filter: list[str] | None) -> list:
    """Instantiate only the requested / enabled models."""
    from models.clip_scorer import CLIPScorer
    from models.patchcore  import PatchCore
    from models.vlm_prompter import VLMPrompter

    models = []

    if (model_filter is None or "clip" in model_filter) and cfg["models"]["clip"]["enabled"]:
        print("  Loading CLIP scorer …")
        models.append(CLIPScorer(cfg["models"]["clip"]))

    if (model_filter is None or "patchcore" in model_filter) and cfg["models"]["patchcore"]["enabled"]:
        print("  Loading PatchCore …")
        models.append(PatchCore(cfg["models"]["patchcore"]))

    if (model_filter is None or "vlm" in model_filter) and cfg["models"]["vlm"]["enabled"]:
        print("  Loading VLM prompter …")
        models.append(VLMPrompter(cfg["models"]["vlm"]))

    if not models:
        print("⚠️  No models enabled. Enable at least one in config.yaml "
              "or pass --models clip patchcore vlm")
        sys.exit(1)

    return models


def main():
    args = parse_args()

    # ── Load & patch config ──────────────────────────────────────────────────
    cfg = load_config(args.config)

    if args.data_root:
        cfg["dataset"]["root"] = args.data_root
    if args.output_dir:
        cfg["output"]["results_dir"] = args.output_dir
    if args.no_plots:
        cfg["eval"]["save_plots"] = False

    # Apply --models flag (force-enable selected, disable others)
    if args.models:
        for key in ["clip", "patchcore", "vlm"]:
            if cfg["models"].get(key) is not None:
                cfg["models"][key]["enabled"] = key in args.models

    categories = args.categories or cfg["dataset"]["categories"] or []
    if not categories:
        from data.mvtec_loader import MVTEC_CATEGORIES
        categories = MVTEC_CATEGORIES

    output_dir = cfg["output"]["results_dir"]

    # ── Banner ───────────────────────────────────────────────────────────────
    print("=" * 62)
    print("  VLM Defect Inspector — Benchmarking Pipeline")
    print("=" * 62)
    print(f"  Dataset root : {cfg['dataset']['root']}")
    print(f"  Categories   : {categories}")
    print(f"  Output dir   : {output_dir}")
    print()

    # ── Build models ─────────────────────────────────────────────────────────
    print("Loading models …")
    models = build_models(cfg, args.models)
    print(f"  ✓ {len(models)} model(s) ready: {[m.name for m in models]}\n")

    # ── Validate data path ───────────────────────────────────────────────────
    root = Path(cfg["dataset"]["root"])
    if not root.exists():
        print(f"❌  Dataset root not found: {root}")
        print("    Download MVTec AD from https://www.mvtec.com/company/research/datasets")
        print("    and extract to the configured path, or pass --data-root <path>")
        sys.exit(1)

    # ── Run benchmark ────────────────────────────────────────────────────────
    from eval.harness import BenchmarkHarness
    harness = BenchmarkHarness(cfg, output_dir=output_dir)
    all_results = harness.run(models, categories)

    # ── Final summary table ──────────────────────────────────────────────────
    from eval.metrics import aggregate_results

    print("\n" + "=" * 62)
    print("  Final Summary (mean across all evaluated categories)")
    print("=" * 62)

    header = f"  {'Model':<35}  {'AUROC':>6}  {'AP':>6}  {'F1':>6}  {'FPR@95':>7}  {'Lat(ms)':>8}  {'img/s':>7}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    for model_name, results in all_results.items():
        cat_results = [r for r in results if r.category != "MEAN"]
        agg = aggregate_results(cat_results)
        print(
            f"  {model_name:<35}  "
            f"{agg.auroc:>6.3f}  "
            f"{agg.ap:>6.3f}  "
            f"{agg.f1_best:>6.3f}  "
            f"{agg.fpr_at_95tpr:>7.3f}  "
            f"{agg.latency_p50_ms:>7.1f}ms  "
            f"{agg.throughput_img_s:>6.1f}"
        )

    print("=" * 62)
    print(f"\n  Full results → {output_dir}/{cfg['output']['report_csv']}")
    if cfg["eval"].get("save_plots"):
        print(f"  Plots        → {output_dir}/plots/")
    print()


if __name__ == "__main__":
    main()
