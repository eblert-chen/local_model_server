"""CLIP + Aesthetic scoring service.

Lazy-loads OpenCLIP ViT-L-14 and LAION Aesthetic Predictor.
Model weights are cached in D:\loca_models\clip-vit-l14\.
"""

from __future__ import annotations

import logging
import math
import os
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

LOCAL_MODELS_ROOT = os.getenv("LOCAL_MODELS_ROOT", "D:/loca_models")
CLIP_CACHE_DIR = os.getenv("CLIP_CACHE_DIR", f"{LOCAL_MODELS_ROOT}/clip-vit-l14")

# ---------------------------------------------------------------------------
# Lazy-loaded model globals
# ---------------------------------------------------------------------------

_clip_model = None
_clip_preprocess = None
_clip_tokenizer = None
_aesthetic_model = None
_device: str = "cpu"


def _ensure_clip_loaded() -> None:
    global _clip_model, _clip_preprocess, _clip_tokenizer, _aesthetic_model, _device

    if _clip_model is not None:
        return

    _device = os.getenv("OPENCLIP_DEVICE", "cpu")

    try:
        import open_clip

        logger.info("Loading OpenCLIP ViT-L-14/openai on %s ...", _device)

        _clip_model, _clip_preprocess, _clip_tokenizer = (
            open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai",
                                                   cache_dir=CLIP_CACHE_DIR)
        )
        _clip_model = _clip_model.to(_device)
        _clip_model.eval()

        _aesthetic_model = _load_aesthetic_head()

        logger.info("CLIP + Aesthetic models loaded.")
    except ImportError:
        logger.warning("open_clip_torch not installed. Scoring will use mocks.")


def _load_aesthetic_head():
    head = torch.nn.Linear(768, 1)

    cache_path = Path(CLIP_CACHE_DIR) / "aesthetic_head.pt"
    if cache_path.exists():
        head.load_state_dict(torch.load(cache_path, map_location=_device))
    else:
        logger.warning("Aesthetic head not found at %s — using random init.", cache_path)
        torch.nn.init.normal_(head.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(head.bias)

    return head.to(_device)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

async def score_clip(prompt: str, image_url: str) -> float:
    _ensure_clip_loaded()

    if _clip_model is None:
        return _mock_clip_score()

    try:
        image = await _download_image(image_url)
        image_tensor = _clip_preprocess(image).unsqueeze(0).to(_device)
        text_tokens = _clip_tokenizer([prompt]).to(_device)

        with torch.no_grad():
            image_features = _clip_model.encode_image(image_tensor)
            text_features = _clip_model.encode_text(text_tokens)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarity = (image_features @ text_features.T).item()

        return float(max(0.0, min(1.0, (similarity + 1.0) / 2.0)))
    except Exception as exc:
        logger.warning("CLIP scoring failed: %s", exc)
        return _mock_clip_score()


async def score_aesthetic(image_url: str) -> float:
    _ensure_clip_loaded()

    if _clip_model is None or _aesthetic_model is None:
        return _mock_aesthetic_score()

    try:
        image = await _download_image(image_url)
        image_tensor = _clip_preprocess(image).unsqueeze(0).to(_device)

        with torch.no_grad():
            features = _clip_model.encode_image(image_tensor)
            score = _aesthetic_model(features).item()

        clamped = 1.0 / (1.0 + math.exp(-score))
        return float(max(0.0, min(1.0, clamped)))
    except Exception as exc:
        logger.warning("Aesthetic scoring failed: %s", exc)
        return _mock_aesthetic_score()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _download_image(url: str) -> Image.Image:
    if url.startswith("https://placehold.co") or url.startswith("data:"):
        return Image.new("RGB", (224, 224), color=(128, 128, 128))

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")


def _mock_clip_score() -> float:
    return 0.72


def _mock_aesthetic_score() -> float:
    return 0.68
