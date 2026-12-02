"""CLIP zero-shot scorer (openai/clip-vit-base-patch32, CPU). No gradio import, so the eval
script can reuse it."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"


class ClipScorer:
    """Callable ``(PIL image, prompts) -> probabilities`` (softmax over the prompts)."""

    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.model = CLIPModel.from_pretrained(model_id).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self._text_cache: dict[tuple[str, ...], torch.Tensor] = {}

    @torch.inference_mode()
    def _text_features(self, prompts: Sequence[str]) -> torch.Tensor:
        key = tuple(prompts)
        if key not in self._text_cache:
            tok = self.processor(text=list(prompts), return_tensors="pt", padding=True)
            f = self.model.get_text_features(**tok)
            f = getattr(f, "pooler_output", f)  # tensor in most versions, output object in some
            self._text_cache[key] = f / f.norm(dim=-1, keepdim=True)
        return self._text_cache[key]

    @torch.inference_mode()
    def __call__(self, image: Image.Image, prompts: Sequence[str]) -> list[float]:
        pix = self.processor(images=image.convert("RGB"), return_tensors="pt")
        f = self.model.get_image_features(**pix)
        f = getattr(f, "pooler_output", f)
        f = f / f.norm(dim=-1, keepdim=True)
        logits = self.model.logit_scale.exp() * f @ self._text_features(prompts).T
        return logits.softmax(dim=-1)[0].tolist()
