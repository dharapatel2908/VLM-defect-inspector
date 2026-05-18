"""
models/patchcore.py
───────────────────
PatchCore anomaly detection (Roth et al., 2022 — "Towards Total Recall in
Industrial Anomaly Detection", CVPR 2022).

Key ideas
---------
1. Extract mid-level patch features from a pretrained backbone (we reuse the
   CLIP ViT to keep dependencies minimal and leverage strong representations).
2. Store all patch features from *normal training images* in a memory bank.
3. Apply greedy coreset subsampling to shrink the bank while preserving coverage.
4. At test time, compute the distance from each test-image patch to its k-nearest
   neighbours in the coreset → max-pool to an image-level anomaly score.

ViT patch feature extraction
-----------------------------
For a ViT-L/14:
  - Input: (B, 3, 224, 224)
  - Patch grid: 16×16 = 256 tokens  (14×14 for stride-14 variant)
  - We hook the output of a middle transformer block and treat each spatial
    token as a patch descriptor.

The implementation is intentionally backbone-agnostic: pass any open_clip model
and choose which block to hook via `patch_layer_idx`.
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import open_clip
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import AnomalyDetector


# ── Greedy coreset subsampling (Johnson-Lindenstrauss accelerated) ──────────

def greedy_coreset(
    features: np.ndarray,       # (N, D)
    coreset_ratio: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    """
    Iterative greedy coreset: keep the subset that maximises coverage
    (minimum over max distances to selected points).

    Falls back to random sampling when N is very small.
    Returns indices into `features`.
    """
    n_total = len(features)
    n_select = max(1, int(n_total * coreset_ratio))

    if n_select >= n_total:
        return np.arange(n_total)

    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(n_total))]
    dists = np.full(n_total, np.inf)

    for _ in tqdm(range(n_select - 1), desc="Coreset", leave=False):
        # distance from every point to the nearest already-selected point
        new = features[selected[-1]]                         # (D,)
        d = np.linalg.norm(features - new, axis=1)          # (N,)
        dists = np.minimum(dists, d)
        selected.append(int(np.argmax(dists)))

    return np.array(selected)


# ── Hook helper ─────────────────────────────────────────────────────────────

class _FeatureHook:
    """Registers a forward hook and stores the last activation."""

    def __init__(self):
        self.features: Optional[torch.Tensor] = None

    def hook_fn(self, module, inp, out):
        # ViT block output: (B, T, D)  where T = 1 (CLS) + num_patches
        self.features = out.detach()

    def register(self, module) -> torch.utils.hooks.RemovableHook:
        return module.register_forward_hook(self.hook_fn)


# ── PatchCore model ─────────────────────────────────────────────────────────

class PatchCore(AnomalyDetector):

    def __init__(self, cfg: dict):
        self.cfg = cfg
        backbone = cfg.get("backbone", "ViT-L-14")
        pretrained = cfg.get("pretrained", "openai")
        self.coreset_ratio = cfg.get("coreset_ratio", 0.1)
        self.k = cfg.get("k_neighbors", 9)
        self.batch_size = cfg.get("batch_size", 32)

        # Block index to hook — roughly the middle of the transformer
        # ViT-L/14 has 24 blocks; block 18 gives good mid-level features
        self.patch_layer_idx = cfg.get("patch_layer_idx", 18)

        # Load backbone (shared weights strategy with CLIPScorer)
        self._clip, _, _ = open_clip.create_model_and_transforms(
            backbone, pretrained=pretrained
        )
        self._clip.eval().to(self.device)

        # Freeze all parameters — we only extract features
        for p in self._clip.parameters():
            p.requires_grad_(False)

        # Memory bank (set after fit())
        self._memory_bank: Optional[np.ndarray] = None   # (M, D)
        self._category: Optional[str] = None

    @property
    def name(self) -> str:
        return f"PatchCore-{self.cfg.get('backbone', 'ViT-L-14')}"

    # ── Feature extraction ──────────────────────────────────────────────────

    def _extract_patch_features(self, loader: DataLoader) -> np.ndarray:
        """
        Run all images through the ViT and collect patch token activations
        from the hooked block (excluding the CLS token).

        Returns: (N_images * N_patches, D)
        """
        transformer_blocks = self._clip.visual.transformer.resblocks
        block = transformer_blocks[self.patch_layer_idx]

        hook = _FeatureHook()
        handle = hook.register(block)

        all_patches: List[np.ndarray] = []

        try:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                for batch in tqdm(loader, desc="Extracting patches", leave=False):
                    imgs = batch[0].to(self.device)   # (B, C, H, W)
                    _ = self._clip.encode_image(imgs)  # triggers hook

                    # hook.features: (B, T, D)  — T = 1 + num_patches
                    feats = hook.features[:, 1:, :]    # drop CLS → (B, P, D)
                    feats = F.normalize(feats, dim=-1)
                    all_patches.append(feats.cpu().float().numpy().reshape(-1, feats.shape[-1]))
        finally:
            handle.remove()

        return np.concatenate(all_patches, axis=0)   # (N*P, D)

    def _extract_image_patch_features(self, loader: DataLoader) -> List[np.ndarray]:
        """
        Same as _extract_patch_features but keeps images separate.
        Returns list of (P, D) arrays — one per image.
        """
        transformer_blocks = self._clip.visual.transformer.resblocks
        block = transformer_blocks[self.patch_layer_idx]

        hook = _FeatureHook()
        handle = hook.register(block)

        per_image: List[np.ndarray] = []

        try:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                for batch in tqdm(loader, desc="Scoring patches", leave=False):
                    imgs = batch[0].to(self.device)
                    _ = self._clip.encode_image(imgs)

                    feats = hook.features[:, 1:, :]    # (B, P, D)
                    feats = F.normalize(feats, dim=-1)
                    for f in feats:
                        per_image.append(f.cpu().float().numpy())  # (P, D)
        finally:
            handle.remove()

        return per_image

    # ── Fit: build memory bank ──────────────────────────────────────────────

    def fit(self, train_loader: DataLoader, category: str) -> None:
        print(f"  [PatchCore] Building memory bank for '{category}'...")
        self._category = category

        # 1. Extract all patch features from normal training images
        all_feats = self._extract_patch_features(train_loader)   # (N*P, D)
        print(f"  [PatchCore] Raw bank: {all_feats.shape[0]:,} patch vectors")

        # 2. Greedy coreset subsampling
        idx = greedy_coreset(all_feats, coreset_ratio=self.coreset_ratio)
        self._memory_bank = all_feats[idx]                        # (M, D)
        print(f"  [PatchCore] Coreset bank: {self._memory_bank.shape[0]:,} vectors "
              f"({self.coreset_ratio*100:.0f}% kept)")

    # ── Inference ───────────────────────────────────────────────────────────

    def score(
        self,
        test_loader: DataLoader,
        category: str,
    ) -> List[float]:
        if self._memory_bank is None:
            raise RuntimeError("Call fit() before score().")

        # Extract per-image patch features
        per_image_feats = self._extract_image_patch_features(test_loader)

        # Build a FAISS flat index over the memory bank for fast KNN
        try:
            import faiss
            d = self._memory_bank.shape[1]
            index = faiss.IndexFlatL2(d)
            index.add(self._memory_bank.astype(np.float32))
            use_faiss = True
        except ImportError:
            # Fall back to brute-force numpy (slow for large banks)
            use_faiss = False

        scores: List[float] = []

        for patches in tqdm(per_image_feats, desc=f"KNN [{category}]", leave=False):
            # patches: (P, D)
            patch_scores = self._knn_distances(patches, use_faiss, index if use_faiss else None)
            # Image-level score = max over patches (localises the worst patch)
            scores.append(float(patch_scores.max()))

        return scores

    def _knn_distances(
        self,
        patches: np.ndarray,           # (P, D)
        use_faiss: bool,
        index,
    ) -> np.ndarray:                    # (P,) distances
        if use_faiss:
            D, _ = index.search(patches.astype(np.float32), self.k)
            # D: (P, k) squared L2 distances
            return D[:, 0]             # distance to nearest neighbour
        else:
            # Brute-force cosine distance (memory bank already L2-normalised)
            sims = patches @ self._memory_bank.T   # (P, M)
            top_k = np.partition(-sims, self.k - 1, axis=1)[:, :self.k]
            return -top_k.mean(axis=1)             # mean similarity → distance
