"""
models/base.py
──────────────
Abstract base class that every anomaly detection approach must implement.
The harness calls only these methods, so swapping backends is trivial.
"""

from __future__ import annotations

import abc
from typing import List, Optional

import torch
from torch.utils.data import DataLoader


class AnomalyDetector(abc.ABC):
    """
    Contract for all defect-detection backends.

    Lifecycle
    ---------
    1. Instantiate with config dict.
    2. Call `fit(train_loader)` if the method needs a memory bank / calibration.
       Zero-shot methods may implement this as a no-op.
    3. Call `score(test_loader)` → list of per-image anomaly scores (higher = more anomalous).
    4. The eval harness handles threshold selection and metric computation.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable identifier used in reports and plots."""

    # ── Fit (memory-bank / calibration) ────────────────────────────────────

    def fit(self, train_loader: DataLoader, category: str) -> None:  # noqa: B027
        """
        Optional training phase.
        Default: no-op (for zero-shot methods).
        PatchCore overrides this to build its coreset.
        """

    # ── Inference ──────────────────────────────────────────────────────────

    @abc.abstractmethod
    def score(
        self,
        test_loader: DataLoader,
        category: str,
    ) -> List[float]:
        """
        Return one anomaly score per test image.
        Higher score  →  more likely to be anomalous.
        Scores need not be calibrated probabilities.
        """

    # ── Helpers ─────────────────────────────────────────────────────────────

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
