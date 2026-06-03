"""OOM-safe base class for local GPU image models.

Every local model inherits from this to get:
  - Thread-safe lazy loading with double-checked locking
  - CUDA OOM fuse: catches OutOfMemoryError during load or inference,
    atomically unloads the pipeline, and returns a placeholder image
  - Emergency VRAM cleanup utility
"""

from __future__ import annotations

import asyncio
import base64
import gc
import logging
import threading
from abc import ABC, abstractmethod
from io import BytesIO

import torch
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def image_to_b64(image: Image.Image, fmt: str = "jpeg", quality: int = 90) -> str:
    buf = BytesIO()
    save_fmt = "JPEG" if fmt.lower() in ("jpeg", "jpg") else "PNG"
    image.save(buf, format=save_fmt, quality=quality)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_any_image(image, width: int = 1024, height: int = 1024) -> "Image.Image":
    """Decode a base64 image or PIL Image, resize to target dims."""
    if isinstance(image, Image.Image):
        return image.resize((width, height), Image.LANCZOS)
    import base64 as _b64
    from io import BytesIO as _BytesIO
    b64_str = image.split(",", 1)[1] if "," in image else image
    img_bytes = _b64.b64decode(b64_str)
    return Image.open(_BytesIO(img_bytes)).convert("RGB").resize((width, height), Image.LANCZOS)


def force_cuda_cleanup():
    logger.critical("OOM detected — emergency VRAM cleanup")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def make_oom_placeholder(model_name: str, width: int = 1024, height: int = 1024,
                         msg: str = "") -> dict:
    """Return a placeholder image dict when GPU OOM occurs."""
    img = Image.new("RGB", (width, height), color=(55, 55, 55))
    draw = ImageDraw.Draw(img)
    lines = ["GPU OutOfMemory", f"Model: {model_name}", msg[:120] if msg else ""]
    y = height // 2 - 30
    for line in lines:
        if line:
            draw.text((width // 2 - 160, y), line, fill=(200, 200, 200))
            y += 24
    return {
        "url": image_to_b64(img, fmt="jpeg", quality=80),
        "model": model_name,
        "seed": None,
        "width": width,
        "height": height,
    }


class LocalBaseModel(ABC):
    """OOM-aware base class for local GPU models.

    Subclasses implement:
      - _load_pipeline() → pipeline object
      - _run_inference(prompt, width, height, steps, guidance, seed, **kwargs) → PIL Image
    """

    model_name: str = "local-base"

    def __init__(self, model_path: str, steps: int = 25, guidance: float = 7.5):
        self._model_path = model_path
        self._pipe: object | None = None
        self._lock = threading.Lock()
        self._infer_steps = steps
        self._infer_guidance = guidance

    @abstractmethod
    def _load_pipeline(self):
        ...

    @abstractmethod
    def _run_inference(self, prompt: str, width: int, height: int, steps: int,
                       guidance: float, seed: int, **kwargs) -> Image.Image:
        ...

    async def generate(
        self, prompt: str, *, num_images: int = 1, width: int = 1024,
        height: int = 1024, seed: int | None = None, **kwargs,
    ) -> list[dict]:
        try:
            self._ensure_loaded()
        except torch.cuda.OutOfMemoryError as e:
            logger.error("OOM during model load: %s", e)
            force_cuda_cleanup()
            return [make_oom_placeholder(self.model_name, width, height, str(e))]

        loop = asyncio.get_running_loop()
        results: list[dict] = []

        for i in range(num_images):
            s = (seed or 0) + i
            try:
                img = await loop.run_in_executor(
                    None,
                    lambda: self._run_inference(
                        prompt, width, height,
                        kwargs.get("num_inference_steps", self._infer_steps),
                        kwargs.get("guidance_scale", self._infer_guidance),
                        s, **kwargs,
                    ),
                )
                results.append({
                    "url": image_to_b64(img),
                    "model": self.model_name,
                    "seed": s,
                    "width": width,
                    "height": height,
                })
            except torch.cuda.OutOfMemoryError as e:
                logger.error("OOM during inference (%s): %s", self.model_name, e)
                self._atomic_unload()
                force_cuda_cleanup()
                results.append(make_oom_placeholder(self.model_name, width, height, str(e)))

        return results

    def _ensure_loaded(self):
        if self._pipe is not None:
            return
        with self._lock:
            if self._pipe is not None:
                return
            logger.info("Loading %s from %s ...", self.model_name, self._model_path)
            self._pipe = self._load_pipeline()
            logger.info("%s loaded", self.model_name)

    def _atomic_unload(self):
        pipe = self._pipe
        self._pipe = None
        if pipe is not None:
            try:
                components = getattr(pipe, "components", None)
                if components:
                    for comp in components.values():
                        if isinstance(comp, torch.nn.Module):
                            try:
                                comp.to("cpu")
                            except Exception:
                                pass
            except Exception:
                pass
            del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self):
        logger.info("Unloading %s", self.model_name)
        self._atomic_unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
