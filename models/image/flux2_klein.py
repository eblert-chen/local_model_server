"""FLUX.2 [klein] 9B — sub-second text-to-image, bf16, 4-step distilled."""

from __future__ import annotations

import logging
import os

import torch

from shared.base_model import LocalBaseModel, _decode_any_image
from models.image.lora_mixin import LoRAMixin

logger = logging.getLogger(__name__)


class Flux2KleinModel(LoRAMixin, LocalBaseModel):
    model_name = "local-flux2-klein"

    def __init__(self, model_path: str | None = None):
        default = os.getenv(
            "LOCAL_FLUX2_KLEIN_PATH",
            f"{os.getenv('LOCAL_MODELS_ROOT', 'D:/loca_models')}/flux2-klein",
        )
        steps = int(os.getenv("LOCAL_FLUX2_KLEIN_STEPS", "4"))
        guidance = float(os.getenv("LOCAL_FLUX2_KLEIN_GUIDANCE", "1.0"))
        super().__init__(model_path or default, steps=steps, guidance=guidance)

    def _load_pipeline(self):
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(self._model_path, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        return pipe

    def _run_inference(self, prompt, width, height, steps, guidance, seed, **kwargs):
        ref_image = kwargs.pop("image", None)
        if ref_image is not None:
            ref_image = _decode_any_image(ref_image, width, height)

        lora_info = self._prepare_lora_kwargs(kwargs)

        try:
            return self._pipe(
                image=ref_image,
                prompt=prompt,
                width=width, height=height,
                num_inference_steps=steps, guidance_scale=guidance,
                generator=torch.Generator("cuda").manual_seed(seed),
                output_type="pil",
                **kwargs,
            ).images[0]
        finally:
            self._unload_lora_kwargs(lora_info)
