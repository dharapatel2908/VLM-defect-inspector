"""
eval/metrics.py
───────────────
All anomaly-detection evaluation metrics in one place.

Metrics computed
----------------
auroc          — area under the ROC curve (threshold-free primary metric)
ap             — average precision (area under precision-recall curve)
f1_best        — best F1 score over all thresholds
accuracy       — accuracy at the best-F1 threshold
fpr_at_95tpr   — false positive rate when TPR = 95%  (industry standard)
threshold      — the decision boundary at the best-F1 point

Timing metrics (supplied by the harness, not computed here)
---------------
latency_p50_ms, latency_p95_ms, latency_p99_ms
throughput_img_s
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    roc_curve,
)


@dataclass
class MetricResult:
    # Detection quality
    auroc: float = float("nan")
    ap: float = float("nan")
    f1_best: float = float("nan")
    accuracy: float = float("nan")
    fpr_at_95tpr: float = float("nan")
    threshold: float = float("nan")

    # Timing
    latency_p50_ms: float = float("nan")
    latency_p95_ms: float = float("nan")
    latency_p99_ms: float = float("nan")
    throughput_img_s: float = float("nan")

    # Context
    model: str = ""
    category: str = ""
    n_normal: int = 0
    n_anomalous: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"  AUROC={self.auroc:.3f}  AP={self.ap:.3f}  "
            f"F1={self.f1_best:.3f}  Acc={self.accuracy:.3f}  "
            f"FPR@95TPR={self.fpr_at_95tpr:.3f}  "
            f"Lat_p50={self.latency_p50_ms:.1f}ms  "
            f"Thruput={self.throughput_img_s:.1f} img/s"
        )


def compute_metrics(
    scores: List[float],
    labels: List[int],
    latencies_ms: Optional[List[float]] = None,
    throughput_img_s: Optional[float] = None,
    model: str = "",
    category: str = "",
) -> MetricResult:
    """
    Parameters
    ----------
    scores        : per-image anomaly scores (higher → more anomalous)
    labels        : ground-truth labels (0 = normal, 1 = anomalous)
    latencies_ms  : per-image wall-clock inference times in milliseconds
    throughput_img_s : batch throughput (images/second)
    """
    scores_arr = np.array(scores, dtype=np.float64)
    labels_arr = np.array(labels, dtype=np.int32)

    result = MetricResult(model=model, category=category)
    result.n_normal    = int((labels_arr == 0).sum())
    result.n_anomalous = int((labels_arr == 1).sum())

    if len(np.unique(labels_arr)) < 2:
        # Cannot compute ranking metrics with a single class
        return result

    # ── AUROC ──────────────────────────────────────────────────────────────
    result.auroc = float(roc_auc_score(labels_arr, scores_arr))

    # ── Average Precision ──────────────────────────────────────────────────
    result.ap = float(average_precision_score(labels_arr, scores_arr))

    # ── Best F1 over all thresholds ────────────────────────────────────────
    thresholds = np.unique(scores_arr)
    best_f1, best_thr, best_acc = 0.0, 0.5, 0.0

    for thr in thresholds:
        preds = (scores_arr >= thr).astype(int)
        f1 = f1_score(labels_arr, preds, zero_division=0.0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
            best_acc = float(accuracy_score(labels_arr, preds))

    result.f1_best  = best_f1
    result.threshold = best_thr
    result.accuracy  = best_acc

    # ── FPR at 95% TPR ─────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(labels_arr, scores_arr)
    # Find the threshold where TPR ≥ 0.95 (first crossing from left)
    idx_95 = np.searchsorted(tpr, 0.95)
    if idx_95 < len(fpr):
        result.fpr_at_95tpr = float(fpr[idx_95])
    else:
        result.fpr_at_95tpr = float(fpr[-1])

    # ── Latency percentiles ────────────────────────────────────────────────
    if latencies_ms:
        lats = np.array(latencies_ms)
        result.latency_p50_ms = float(np.percentile(lats, 50))
        result.latency_p95_ms = float(np.percentile(lats, 95))
        result.latency_p99_ms = float(np.percentile(lats, 99))

    if throughput_img_s is not None:
        result.throughput_img_s = throughput_img_s

    return result


def aggregate_results(results: List[MetricResult]) -> MetricResult:
    """Mean-aggregate per-category results into an overall summary."""
    keys = ["auroc", "ap", "f1_best", "accuracy", "fpr_at_95tpr",
            "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput_img_s"]

    agg = MetricResult(model=results[0].model if results else "", category="MEAN")
    agg.n_normal    = sum(r.n_normal    for r in results)
    agg.n_anomalous = sum(r.n_anomalous for r in results)

    for k in keys:
        vals = [getattr(r, k) for r in results if not np.isnan(getattr(r, k))]
        if vals:
            setattr(agg, k, float(np.mean(vals)))

    return agg
