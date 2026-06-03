"""LoRA mixin for local image models.

Adds LoRA weight loading and application. Works with any diffusers pipeline
that supports load_lora_weights() — SDXL, Flux, etc.

Usage in a model class:
    class MyModel(LoRAMixin, LocalBaseModel):
        def _run_inference(self, prompt, width, height, steps, guidance, seed, **kwargs):
            lora_info = self._prepare_lora_kwargs(kwargs)
            result = self._pipe(...)
            self._unload_lora_kwargs(lora_info)
            return result
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class LoRAMixin:
    """Mixin that adds LoRA (Low-Rank Adaptation) capability.

    Supports loading a LoRA from a local .safetensors file and applying it
    with a configurable scale during inference.
    """

    _lora_loaded: bool = False
    _lora_scale: float = 0.75
    _active_lora_path: str = ""

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_lora(self, lora_path: str, scale: float = 0.75) -> bool:
        """Load LoRA weights onto the pipeline. Returns True on success."""
        if self._pipe is None:
            self._ensure_loaded()

        if self._lora_loaded and self._active_lora_path == lora_path:
            return True

        self._lora_scale = scale

        try:
            # Unload previous LoRA if any
            if self._lora_loaded:
                self._pipe.unload_lora_weights()

            self._pipe.load_lora_weights(lora_path, weight_name=lora_path)
            self._lora_loaded = True
            self._active_lora_path = lora_path
            logger.info("LoRA loaded from %s (scale=%.2f)", lora_path, scale)
            return True
        except Exception as exc:
            logger.warning("LoRA load failed from %s: %s", lora_path, exc)
            self._lora_loaded = False
            self._active_lora_path = ""
            return False

    # ------------------------------------------------------------------
    # Apply during inference
    # ------------------------------------------------------------------

    def _prepare_lora_kwargs(self, kwargs: dict) -> dict | None:
        """Pop lora_path/lora_scale from kwargs, optionally load a per-request LoRA.
        Returns info dict for _unload_lora_kwargs, or None if nothing was done.
        """
        lora_path = kwargs.pop("lora_path", None)
        lora_scale = float(kwargs.pop("lora_scale", self._lora_scale))

        if lora_path is None:
            return None

        previously_loaded = self._lora_loaded
        previous_path = self._active_lora_path

        if not self.load_lora(str(lora_path), lora_scale):
            return None

        return {
            "was_loaded": previously_loaded,
            "previous_path": previous_path,
            "current_path": lora_path,
        }

    def _unload_lora_kwargs(self, lora_info: dict | None):
        """Restore previous LoRA state after per-request override."""
        if lora_info is None:
            return

        # If there was a previously loaded LoRA, restore it
        if lora_info["was_loaded"] and lora_info["previous_path"]:
            self.load_lora(lora_info["previous_path"])
        else:
            # Unload the per-request LoRA
            try:
                if self._lora_loaded:
                    self._pipe.unload_lora_weights()
            except Exception:
                pass
            self._lora_loaded = False
            self._active_lora_path = ""
