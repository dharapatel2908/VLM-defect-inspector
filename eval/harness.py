"""
eval/harness.py
───────────────
Benchmarking harness — the engine that:

  1. Iterates over every (model, category) pair.
  2. Times fit() and score() separately with configurable warmup.
  3. Measures per-image latency (individual calls) and batch throughput.
  4. Calls compute_metrics() and aggregates results.
  5. Writes a per-run CSV and per-model summary CSV.
  6. Optionally renders AUROC / PR / latency comparison plots.
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from data.mvtec_loader import build_dataloaders
from eval.metrics import MetricResult, compute_metrics, aggregate_results
from models.base import AnomalyDetector


# ── Timing helpers ──────────────────────────────────────────────────────────

def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_batch_score(
    model: AnomalyDetector,
    test_loader,
    category: str,
    n_runs: int = 3,
    warmup: int = 1,
) -> tuple[List[float], List[float], float]:
    """
    Returns (scores, per_image_latencies_ms, throughput_img_s).
    We repeat the full test pass `n_runs` times after `warmup` discarded runs.
    """
    all_scores = None
    latency_runs: List[float] = []   # total time per complete pass
    n_images = len(test_loader.dataset)

    for run_idx in range(warmup + n_runs):
        _sync()
        t0 = time.perf_counter()
        scores = model.score(test_loader, category)
        _sync()
        t1 = time.perf_counter()

        if run_idx >= warmup:
            latency_runs.append(t1 - t0)
            if all_scores is None:
                all_scores = scores   # use first non-warmup run for scores

    median_pass_s = float(np.median(latency_runs))
    throughput    = n_images / median_pass_s          # img/s

    # Per-image latencies: re-score one-by-one to get a latency distribution
    # (we do a single pass for this; repeat n_runs times for stability)
    per_img_lats: List[float] = _measure_per_image_latency(model, test_loader, category, n_runs)

    return all_scores, per_img_lats, throughput


def _measure_per_image_latency(
    model: AnomalyDetector,
    test_loader,
    category: str,
    n_runs: int = 3,
) -> List[float]:
    """
    Wrap the test loader with a single-image batch to measure per-image
    inference time without batching amortisation.
    """
    from torch.utils.data import DataLoader

    single_loader = DataLoader(
        test_loader.dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    all_lats: List[List[float]] = []

    for _ in range(n_runs):
        run_lats: List[float] = []
        for batch in single_loader:
            _sync()
            t0 = time.perf_counter()
            model.score(
                DataLoader(
                    [batch],         # single-item "loader" trick
                    batch_size=None,
                ),
                category,
            )
            _sync()
            t1 = time.perf_counter()
            run_lats.append((t1 - t0) * 1000.0)

        all_lats.append(run_lats)

    # Average latency per image position across runs
    median_lats = [float(np.median([all_lats[r][i] for r in range(n_runs)]))
                   for i in range(len(all_lats[0]))]
    return median_lats


# ── Harness ─────────────────────────────────────────────────────────────────

class BenchmarkHarness:

    def __init__(self, cfg: dict, output_dir: str | Path = "./results"):
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "plots").mkdir(exist_ok=True)

        self.warmup_batches: int = cfg["eval"].get("warmup_batches", 2)
        self.timing_runs: int   = cfg["eval"].get("timing_runs", 3)

    # ── Main entry ──────────────────────────────────────────────────────────

    def run(
        self,
        models: List[AnomalyDetector],
        categories: List[str],
    ) -> Dict[str, List[MetricResult]]:
        """
        Returns dict: model_name → [MetricResult per category]
        """
        all_results: Dict[str, List[MetricResult]] = {m.name: [] for m in models}
        dataset_cfg = self.cfg["dataset"]

        for category in categories:
            print(f"\n{'─'*60}")
            print(f"  Category: {category.upper()}")
            print(f"{'─'*60}")

            train_loader, test_loader, labels = build_dataloaders(
                root=dataset_cfg["root"],
                category=category,
                image_size=dataset_cfg["image_size"],
                center_crop=dataset_cfg["center_crop"],
                batch_size=max(
                    self.cfg["models"].get("clip", {}).get("batch_size", 32),
                    self.cfg["models"].get("patchcore", {}).get("batch_size", 32),
                ),
            )

            for model in models:
                print(f"\n  ▶ {model.name}")

                # ── Fit ─────────────────────────────────────────────────────
                _sync()
                t_fit0 = time.perf_counter()
                model.fit(train_loader, category)
                _sync()
                t_fit1 = time.perf_counter()
                fit_s = t_fit1 - t_fit0

                # ── Score + timing ───────────────────────────────────────────
                scores, per_img_lats, throughput = _time_batch_score(
                    model, test_loader, category,
                    n_runs=self.timing_runs,
                    warmup=self.warmup_batches,
                )

                # ── Metrics ──────────────────────────────────────────────────
                result = compute_metrics(
                    scores=scores,
                    labels=labels,
                    latencies_ms=per_img_lats,
                    throughput_img_s=throughput,
                    model=model.name,
                    category=category,
                )
                print(result.summary())
                print(f"    fit_time={fit_s:.1f}s")

                all_results[model.name].append(result)

                # ── Save raw scores ──────────────────────────────────────────
                if self.cfg["eval"].get("save_scores", True):
                    self._save_scores(scores, labels, model.name, category)

        # ── Per-model aggregation ─────────────────────────────────────────────
        self._write_csv(all_results)

        if self.cfg["eval"].get("save_plots", True):
            self._render_plots(all_results)

        return all_results

    # ── Persistence helpers ──────────────────────────────────────────────────

    def _save_scores(
        self,
        scores: List[float],
        labels: List[int],
        model_name: str,
        category: str,
    ):
        safe_name = model_name.replace("/", "-").replace(" ", "_")
        path = self.output_dir / f"scores_{safe_name}_{category}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["score", "label"])
            w.writerows(zip(scores, labels))

    def _write_csv(self, all_results: Dict[str, List[MetricResult]]):
        rows = []
        for model_name, results in all_results.items():
            for r in results:
                rows.append(r.to_dict())
            # Aggregate row
            agg = aggregate_results(results)
            rows.append(agg.to_dict())

        out_path = self.output_dir / self.cfg["output"]["report_csv"]
        if rows:
            with open(out_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        print(f"\n  ✓ Report written → {out_path}")

    # ── Plots ────────────────────────────────────────────────────────────────

    def _render_plots(self, all_results: Dict[str, List[MetricResult]]):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            print("  matplotlib/seaborn not installed — skipping plots.")
            return

        plots_dir = self.output_dir / "plots"

        # ── 1. AUROC heatmap (models × categories) ─────────────────────────
        model_names = list(all_results.keys())
        categories  = [r.category for r in next(iter(all_results.values()))
                       if r.category != "MEAN"]

        matrix = np.full((len(model_names), len(categories)), np.nan)
        for mi, mname in enumerate(model_names):
            cat_results = {r.category: r for r in all_results[mname]}
            for ci, cat in enumerate(categories):
                if cat in cat_results:
                    matrix[mi, ci] = cat_results[cat].auroc

        fig, ax = plt.subplots(figsize=(max(10, len(categories) * 0.8),
                                        max(4,  len(model_names) * 1.2)))
        sns.heatmap(
            matrix,
            xticklabels=categories,
            yticklabels=model_names,
            annot=True, fmt=".2f", cmap="RdYlGn",
            vmin=0.5, vmax=1.0, ax=ax, linewidths=0.5,
        )
        ax.set_title("AUROC by Model × Category", fontsize=14, fontweight="bold")
        ax.set_xlabel("Category")
        ax.set_ylabel("Model")
        plt.tight_layout()
        plt.savefig(plots_dir / "auroc_heatmap.png", dpi=150)
        plt.close()

        # ── 2. Latency / Throughput bar chart ──────────────────────────────
        agg_by_model = {
            name: aggregate_results([r for r in results if r.category != "MEAN"])
            for name, results in all_results.items()
        }

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        names = list(agg_by_model.keys())
        lats  = [agg_by_model[n].latency_p50_ms  for n in names]
        thrus = [agg_by_model[n].throughput_img_s for n in names]

        axes[0].bar(names, lats, color=sns.color_palette("Set2", len(names)))
        axes[0].set_title("Median Per-Image Latency (ms)")
        axes[0].set_ylabel("ms (lower is better)")
        axes[0].tick_params(axis="x", rotation=20)

        axes[1].bar(names, thrus, color=sns.color_palette("Set2", len(names)))
        axes[1].set_title("Batch Throughput (img/s)")
        axes[1].set_ylabel("img/s (higher is better)")
        axes[1].tick_params(axis="x", rotation=20)

        plt.suptitle("Efficiency Comparison", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(plots_dir / "latency_throughput.png", dpi=150)
        plt.close()

        # ── 3. Per-category AUROC bar chart ────────────────────────────────
        fig, ax = plt.subplots(figsize=(max(12, len(categories) * 0.9), 5))
        x = np.arange(len(categories))
        width = 0.8 / max(len(model_names), 1)
        palette = sns.color_palette("Set2", len(model_names))

        for mi, mname in enumerate(model_names):
            cat_results = {r.category: r for r in all_results[mname]}
            vals = [cat_results.get(c, MetricResult()).auroc for c in categories]
            ax.bar(x + mi * width, vals, width, label=mname, color=palette[mi], alpha=0.85)

        ax.set_xticks(x + width * (len(model_names) - 1) / 2)
        ax.set_xticklabels(categories, rotation=30, ha="right")
        ax.axhline(y=0.9, color="gray", linestyle="--", linewidth=0.8, label="0.9 target")
        ax.set_ylim(0.4, 1.02)
        ax.set_ylabel("AUROC")
        ax.set_title("AUROC per Category", fontsize=14, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "auroc_per_category.png", dpi=150)
        plt.close()

        print(f"  ✓ Plots saved → {plots_dir}")
