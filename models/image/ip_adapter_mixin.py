"""IP-Adapter / Face ID mixin for SDXL pipelines.

Provides character consistency by conditioning generation on a reference image.
Currently supported by SDXL-based models (juggernaut-x, animagine-xl).

Usage in a model class:
    class MyModel(IPAdapterMixin, LocalBaseModel):
        def _load_pipeline(self):
            pipe = ...
            self.load_ip_adapter("path/to/ip-adapter", scale=0.8)
            return pipe

        def _run_inference(self, prompt, width, height, steps, guidance, seed, **kwargs):
            kwargs = self._prepare_ip_adapter_kwargs(kwargs)
            return self._pipe(..., **kwargs).images[0]
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from shared.base_model import _decode_any_image

logger = logging.getLogger(__name__)

# Standard IP-Adapter weight filenames for SDXL
IP_ADAPTER_SDXL_WEIGHTS = "ip-adapter-plus_sdxl_vit-h.safetensors"
IP_ADAPTER_FACEID_WEIGHTS = "ip-adapter-faceid-plusv2_sdxl.bin"
FACEID_CLIP_WEIGHTS = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"


class IPAdapterMixin:
    """Mixin that adds IP-Adapter (Image Prompt Adapter) capability.

    Attrs:
        _ip_adapter_loaded: bool
        _ip_adapter_scale: float — default scale applied to all generations
    """

    _ip_adapter_loaded: bool = False
    _ip_adapter_scale: float = 0.8

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_ip_adapter(
        self,
        adapter_path: str = "",
        scale: float = 0.8,
        use_face_id: bool = False,
    ) -> bool:
        """Load IP-Adapter weights onto the pipeline. Returns True on success."""
        if self._pipe is None:
            self._ensure_loaded()

        if self._ip_adapter_loaded:
            return True

        if not adapter_path:
            from config import config as srv_cfg
            adapter_path = getattr(srv_cfg, "ip_adapter_path", "") or "h94/IP-Adapter"

        self._ip_adapter_scale = scale

        try:
            if use_face_id:
                self._pipe.load_ip_adapter(
                    adapter_path,
                    subfolder="models",
                    weight_name=IP_ADAPTER_FACEID_WEIGHTS,
                    image_encoder_folder=FACEID_CLIP_WEIGHTS,
                )
            else:
                self._pipe.load_ip_adapter(
                    adapter_path,
                    weight_name=IP_ADAPTER_SDXL_WEIGHTS,
                )
            self._pipe.set_ip_adapter_scale(scale)
            self._ip_adapter_loaded = True
            logger.info(
                "IP-Adapter loaded from %s (scale=%.2f, face_id=%s)",
                adapter_path, scale, use_face_id,
            )
            return True
        except Exception as exc:
            logger.warning("IP-Adapter load failed from %s: %s", adapter_path, exc)
            self._ip_adapter_loaded = False
            return False

    # ------------------------------------------------------------------
    # Apply during inference
    # ------------------------------------------------------------------

    def _prepare_ip_adapter_kwargs(self, kwargs: dict) -> dict:
        """Pop ip_adapter_image, face_id_image, their scales from kwargs
        and prepare the actual pipeline kwargs.

        Call this at the start of _run_inference.
        """
        ip_image_b64 = kwargs.pop("ip_adapter_image", None)
        face_image_b64 = kwargs.pop("face_id_image", None)
        ip_scale = float(kwargs.pop("ip_adapter_scale", self._ip_adapter_scale))
        face_scale = float(kwargs.pop("face_id_scale", 0.9))

        # Decode and pick the right image
        adapter_image = None

        if face_image_b64 is not None:
            adapter_image = _decode_any_image(face_image_b64, 224, 224)
            if self._ip_adapter_loaded:
                self._pipe.set_ip_adapter_scale(face_scale)
        elif ip_image_b64 is not None:
            adapter_image = _decode_any_image(ip_image_b64, 224, 224)
            if self._ip_adapter_loaded:
                self._pipe.set_ip_adapter_scale(ip_scale)

        if adapter_image is not None and self._ip_adapter_loaded:
            kwargs["ip_adapter_image"] = adapter_image

        return kwargs
