"""Animagine XL 4.0 — SDXL anime finetune, tag-ordering trained."""

from __future__ import annotations

import logging
import os

import torch

from shared.base_model import LocalBaseModel, _decode_any_image
from models.image.ip_adapter_mixin import IPAdapterMixin
from models.image.lora_mixin import LoRAMixin

logger = logging.getLogger(__name__)


class AnimagineXLModel(IPAdapterMixin, LoRAMixin, LocalBaseModel):
    model_name = "local-animagine-xl"

    def __init__(self, model_path: str | None = None):
        default = os.getenv(
            "LOCAL_ANIMAGINE_XL_PATH",
            f"{os.getenv('LOCAL_MODELS_ROOT', 'D:/loca_models')}/animagine-xl-4.0",
        )
        steps = int(os.getenv("LOCAL_ANIMAGINE_XL_STEPS", "28"))
        guidance = float(os.getenv("LOCAL_ANIMAGINE_XL_GUIDANCE", "5.0"))
        super().__init__(model_path or default, steps=steps, guidance=guidance)

    def _load_pipeline(self):
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(
            self._model_path, torch_dtype=torch.bfloat16,
        )
        pipe.enable_model_cpu_offload()
        # Try to load IP-Adapter if available
        ip_path = os.getenv("IP_ADAPTER_PATH", "h94/IP-Adapter")
        self.load_ip_adapter(ip_path, scale=0.8)
        return pipe

    def _run_inference(self, prompt, width, height, steps, guidance, seed, **kwargs):
        ref_image = kwargs.pop("image", None)
        ref_strength = float(kwargs.pop("strength", 0.8))
        if width > height:
            width, height = 1216, 832
        else:
            width, height = 832, 1216
        if ref_image is not None:
            ref_image = _decode_any_image(ref_image, width, height)

        # IP-Adapter / LoRA
        kwargs = self._prepare_ip_adapter_kwargs(kwargs)
        lora_info = self._prepare_lora_kwargs(kwargs)

        neg_prompt = kwargs.pop("negative_prompt", None)

        try:
            return self._pipe(
                prompt=prompt,
                negative_prompt=neg_prompt,
                image=ref_image,
                strength=ref_strength,
                width=width, height=height,
                num_inference_steps=steps, guidance_scale=guidance,
                generator=torch.Generator("cuda").manual_seed(seed),
                output_type="pil",
                **kwargs,
            ).images[0]
        finally:
            self._unload_lora_kwargs(lora_info)
