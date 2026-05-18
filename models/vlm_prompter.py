"""
models/vlm_prompter.py
──────────────────────
VLM zero-shot anomaly detection using a local HuggingFace model.

Model: llava-hf/llava-1.5-7b-hf  (free, open-source, downloads automatically)

Anomaly score
─────────────
  1.0  → model said DEFECTIVE
  0.0  → model said NORMAL
  0.5  → ambiguous response (conservative fallback)
"""

from __future__ import annotations

import re
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import AnomalyDetector

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    img = (t.cpu().float() * _STD + _MEAN).clamp(0, 1)
    return Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))


class VLMPrompter(AnomalyDetector):

    DEFECTIVE_RE = re.compile(r"\bDEFECTIVE\b", re.IGNORECASE)
    NORMAL_RE    = re.compile(r"\bNORMAL\b",    re.IGNORECASE)

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._max_tokens = cfg.get("max_new_tokens", 16)
        self.prompt_tpl  = cfg.get(
            "prompt_template",
            "You are a quality-control inspector examining a {category}. "
            "Look carefully for any crack, scratch, dent, contamination, "
            "missing part, or structural anomaly. "
            "Reply with exactly one word: DEFECTIVE or NORMAL.",
        )
        self._init_local(cfg)

    def _init_local(self, cfg: dict):
        from transformers import (
            AutoProcessor,
            LlavaForConditionalGeneration,
            BitsAndBytesConfig,
        )

        model_id = cfg.get("local_model", "llava-hf/llava-1.5-7b-hf")
        self._processor = AutoProcessor.from_pretrained(model_id)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        self._model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )

        self._model.eval()
        self._model_id = model_id
        
    @property
    def name(self) -> str:
        return f"VLM-{self._model_id.split('/')[-1]}"

    def _parse(self, text: str) -> float:
        if self.DEFECTIVE_RE.search(text):
            return 1.0
        if self.NORMAL_RE.search(text):
            return 0.0
        return 0.5

    def _query(self, img: Image.Image, category: str) -> float:
        prompt = (
            "USER: <image>\n"
            + self.prompt_tpl.format(category=category)
            + "\nASSISTANT:"
        )
        inputs = self._processor(
            text=prompt, images=img, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self._max_tokens,
                do_sample=False,
            )
        generated = out[0, inputs["input_ids"].shape[1]:]
        return self._parse(
            self._processor.decode(generated, skip_special_tokens=True).strip()
        )

    def score(self, test_loader: DataLoader, category: str) -> List[float]:
        scores: List[float] = []
        for batch in tqdm(test_loader, desc=f"VLM [{category}]", leave=False):
            for img_tensor in batch[0]:
                try:
                    s = self._query(tensor_to_pil(img_tensor), category)
                except Exception as exc:
                    print(f"\n  [VLM] Warning: {exc} — using 0.5")
                    s = 0.5
                scores.append(s)
        return scores