"""
models/clip_scorer.py
─────────────────────
CLIP-based zero-shot anomaly detection.

Strategy
--------
For each test image we compute:

  score(x) = mean_{a in anomaly_prompts} sim(img, a)
           - mean_{n in normal_prompts}  sim(img, n)

where sim() is cosine similarity between CLIP image and text embeddings.

A higher score → more anomalous.

This is entirely zero-shot: no MVTec training images are used at all.
Prompt templates accept {category} as a placeholder, filled at runtime.
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import open_clip
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import AnomalyDetector


class CLIPScorer(AnomalyDetector):

    def __init__(self, cfg: dict):
        self.cfg = cfg
        backbone = cfg.get("backbone", "ViT-L-14")
        pretrained = cfg.get("pretrained", "openai")
        self.batch_size = cfg.get("batch_size", 32)
        self.normal_templates: List[str] = cfg["normal_prompts"]
        self.anomaly_templates: List[str] = cfg["anomaly_prompts"]

        # Load CLIP model
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            backbone, pretrained=pretrained
        )
        self._tokenizer = open_clip.get_tokenizer(backbone)
        self._model.eval().to(self.device)

        # Cache text embeddings per category to avoid redundant tokenization
        self._text_cache: Dict[str, tuple] = {}

    @property
    def name(self) -> str:
        return f"CLIP-{self.cfg.get('backbone', 'ViT-L-14')}"

    # ── Fit: encode category text embeddings ────────────────────────────────

    def fit(self, train_loader: DataLoader, category: str) -> None:
        """Pre-compute and cache text embeddings for this category."""
        self._cache_text_embeddings(category)

    def _cache_text_embeddings(self, category: str) -> None:
        if category in self._text_cache:
            return

        def encode_texts(templates: List[str]) -> torch.Tensor:
            texts = [t.format(category=category) for t in templates]
            tokens = self._tokenizer(texts).to(self.device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                embs = self._model.encode_text(tokens)
            embs = F.normalize(embs, dim=-1)
            return embs.mean(dim=0, keepdim=True)   # ensemble → single vector

        normal_emb = encode_texts(self.normal_templates)     # (1, D)
        anomaly_emb = encode_texts(self.anomaly_templates)   # (1, D)
        self._text_cache[category] = (normal_emb, anomaly_emb)

    # ── Inference ───────────────────────────────────────────────────────────

    def score(
        self,
        test_loader: DataLoader,
        category: str,
    ) -> List[float]:
        """
        Returns per-image anomaly scores.
        score > 0  → model leans anomalous
        score < 0  → model leans normal
        """
        self._cache_text_embeddings(category)
        normal_emb, anomaly_emb = self._text_cache[category]

        all_scores: List[float] = []

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            for batch in tqdm(test_loader, desc=f"CLIP [{category}]", leave=False):
                imgs = batch[0].to(self.device)           # (B, C, H, W)

                img_embs = self._model.encode_image(imgs) # (B, D)
                img_embs = F.normalize(img_embs, dim=-1)

                sim_normal  = (img_embs @ normal_emb.T).squeeze(-1)   # (B,)
                sim_anomaly = (img_embs @ anomaly_emb.T).squeeze(-1)  # (B,)

                scores = (sim_anomaly - sim_normal).cpu().numpy()
                all_scores.extend(scores.tolist())

        return all_scores

    # ── Latency probe (single image) ────────────────────────────────────────

    def latency_probe(self, image_tensor: torch.Tensor, category: str) -> float:
        """Returns inference time in ms for one image."""
        self._cache_text_embeddings(category)
        normal_emb, anomaly_emb = self._text_cache[category]

        img = image_tensor.unsqueeze(0).to(self.device)
        # Warmup
        for _ in range(3):
            with torch.no_grad():
                _ = self._model.encode_image(img)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            emb = F.normalize(self._model.encode_image(img), dim=-1)
            _ = (emb @ anomaly_emb.T) - (emb @ normal_emb.T)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        return (t1 - t0) * 1000.0
