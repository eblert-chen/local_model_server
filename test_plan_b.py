"""Validate Plan B v2 — manual component lifecycle, no offload hook conflict.

Strategy:
  1. Load pipeline WITHOUT offload → all components on CPU
  2. Manually move text_encoder to GPU → encode_prompt → move back to CPU
  3. Free text_encoder from RAM
  4. Apply sequential_cpu_offload (only affects transformer + VAE)
  5. Run inference with pre-computed prompt_embeds
"""
from __future__ import annotations

import gc
import sys
import time
import logging
from pathlib import Path

import torch
import psutil
from PIL import Image, ImageDraw

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("plan-b")

MODEL_PATH = Path("D:/loca_models/qwen-image-layered-fp8")


def ram_gb() -> float:
    return psutil.Process().memory_info().rss / (1024**3)


def vram_gb() -> float:
    return torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0


def free_component(pipe, attr: str) -> None:
    """Move to CPU, delete attribute, collect garbage."""
    comp = getattr(pipe, attr, None)
    if comp is None:
        return
    try:
        comp.to("cpu")
    except Exception:
        pass
    try:
        setattr(pipe, attr, None)
    except Exception:
        pass
    del comp
    gc.collect()
    torch.cuda.empty_cache()


def make_test_image() -> Image.Image:
    img = Image.new("RGBA", (1024, 1024), color=(40, 40, 80, 255))
    draw = ImageDraw.Draw(img)
    for i in range(0, 1024, 4):
        c = 40 + i // 8
        draw.rectangle([(0, i), (1024, i + 3)], fill=(c, c, c + 40, 255))
    draw.ellipse([(200, 200), (500, 500)], fill=(220, 60, 60, 255))
    draw.rectangle([(550, 300), (850, 700)], fill=(60, 200, 80, 255))
    draw.text((300, 750), "TEST LAYERS", fill=(255, 255, 200, 255))
    return img


def main() -> int:
    from diffusers import QwenImageLayeredPipeline

    image = make_test_image()
    logger.info("RAM start: %.1f GB | VRAM: %.1f GB", ram_gb(), vram_gb())

    # ═══════════════════════════════════════════════════════════════
    # Stage 1: Load pipeline — ALL components on CPU, NO offload yet
    # ═══════════════════════════════════════════════════════════════
    logger.info("Loading pipeline (everything on CPU) ...")
    t0 = time.perf_counter()
    pipe = QwenImageLayeredPipeline.from_pretrained(
        str(MODEL_PATH), torch_dtype=torch.bfloat16,
    )
    # NO offload yet — everything stays on CPU
    load_sec = time.perf_counter() - t0
    logger.info("Loaded in %.1f s | RAM: %.1f GB | VRAM: %.1f GB",
                load_sec, ram_gb(), vram_gb())

    # ═══════════════════════════════════════════════════════════════
    # Stage 2: Encode prompt (text_encoder → GPU → encode → CPU)
    # ═══════════════════════════════════════════════════════════════
    logger.info("Encoding prompt (text_encoder → GPU) ...")
    t1 = time.perf_counter()

    prompt_text = "Decompose this image into separate layers"
    neg_text = " "

    # Move text_encoder to GPU
    pipe.text_encoder.to("cuda")
    logger.info("  text_encoder on GPU | VRAM: %.1f GB", vram_gb())

    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
        prompt=prompt_text,
        device=pipe.device,
        num_images_per_prompt=1,
    )
    neg_prompt_embeds, neg_prompt_embeds_mask = pipe.encode_prompt(
        prompt=neg_text,
        device=pipe.device,
        num_images_per_prompt=1,
    )

    encode_sec = time.perf_counter() - t1
    logger.info("Encoded in %.1f s | VRAM peak: %.1f GB", encode_sec, vram_gb())

    # Move text_encoder back to CPU
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    logger.info("  text_encoder back on CPU | VRAM: %.1f GB", vram_gb())

    # ═══════════════════════════════════════════════════════════════
    # Stage 3: FREE TEXT_ENCODER — save ~15.6 GB RAM
    # ═══════════════════════════════════════════════════════════════
    ram_before_free = ram_gb()

    # Save metadata that __call__ still needs after text_encoder is freed
    _te_dtype = pipe.text_encoder.dtype

    free_component(pipe, "text_encoder")

    # Replace with a lightweight stub — __call__ reads .dtype at line 694
    class _TextEncoderStub:
        dtype = _te_dtype
        config = None  # not used in post-encode code path
    pipe.text_encoder = _TextEncoderStub()

    ram_after_free = ram_gb()
    logger.info("Freed text_encoder | RAM: %.1f → %.1f GB (saved %.1f GB)",
                ram_before_free, ram_after_free, ram_before_free - ram_after_free)

    # ═══════════════════════════════════════════════════════════════
    # Stage 4: Apply offload for transformer + VAE, then infer
    # ═══════════════════════════════════════════════════════════════
    pipe.enable_sequential_cpu_offload()
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    logger.info("Sequential offload enabled | VRAM: %.1f GB", vram_gb())

    logger.info("Running inference (DiT 50 steps, text_encoder=FREED) ...")
    t2 = time.perf_counter()

    with torch.inference_mode():
        output = pipe(
            image=image.resize((640, 640)).convert("RGBA"),
            prompt=prompt_text,
            negative_prompt=None,  # must be None when passing negative_prompt_embeds
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds=neg_prompt_embeds,
            negative_prompt_embeds_mask=neg_prompt_embeds_mask,
            true_cfg_scale=4.0,
            num_inference_steps=50,
            num_images_per_prompt=1,
            layers=4,
            resolution=640,
            cfg_normalize=True,
            generator=torch.Generator(device="cuda").manual_seed(42),
        )

    infer_sec = time.perf_counter() - t2
    ram_peak = ram_gb()
    vram_peak = torch.cuda.max_memory_allocated() / (1024**3)
    logger.info("Inference: %.1f s | RAM peak: %.1f GB | VRAM peak: %.1f GB",
                infer_sec, ram_peak, vram_peak)

    # ═══════════════════════════════════════════════════════════════
    # Stage 5: Results
    # ═══════════════════════════════════════════════════════════════
    output_images = output.images[0]
    out_dir = Path("D:/loca_models/qwen_layered_test_output_plan_b")
    out_dir.mkdir(exist_ok=True)
    for i, img in enumerate(output_images):
        path = out_dir / f"layer_{i}.png"
        img.save(str(path))
        logger.info("Layer %d: %s (%dx%d)", i, path, *img.size)

    # ═══════════════════════════════════════════════════════════════
    # Cleanup
    # ═══════════════════════════════════════════════════════════════
    for attr in ("transformer", "vae"):
        free_component(pipe, attr)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ram_end = ram_gb()
    logger.info("After cleanup | RAM: %.1f GB", ram_end)
    logger.info("✅ Plan B v2 SUCCESS — %d layers | total: %.0f s",
                len(output_images), load_sec + encode_sec + infer_sec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
