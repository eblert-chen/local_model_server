"""Minimal smoke test — verify Qwen-Image-Layered FP8 can load + infer on 5090 24GB.

Usage:
    python test_qwen_layered.py [image_path]

If no image path is given, a test pattern image is used.
"""
from __future__ import annotations

import gc
import sys
import time
import logging
from pathlib import Path

import torch
from PIL import Image, ImageDraw

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("test-qwen")

MODEL_PATH = Path("D:/loca_models/qwen-image-layered-fp8")


def make_test_image() -> Image.Image:
    """Create a simple test image with text and shapes for layer decomposition."""
    img = Image.new("RGBA", (1024, 1024), color=(40, 40, 80, 255))
    draw = ImageDraw.Draw(img)
    # Background gradient imitation
    for i in range(0, 1024, 4):
        c = 40 + i // 8
        draw.rectangle([(0, i), (1024, i + 3)], fill=(c, c, c + 40))
    # A red circle
    draw.ellipse([(200, 200), (500, 500)], fill=(220, 60, 60), outline=(255, 255, 255), width=3)
    # A green rectangle
    draw.rectangle([(550, 300), (850, 700)], fill=(60, 200, 80), outline=(255, 255, 255), width=3)
    # Text
    draw.text((300, 750), "TEST LAYERS", fill=(255, 255, 200))
    return img


def main() -> int:
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    # --- Stage 0: Resolve test image ---
    if image_path:
        test_image = Image.open(image_path).convert("RGBA")
        logger.info("Using image: %s (%dx%d)", image_path, *test_image.size)
    else:
        test_image = make_test_image()
        logger.info("Using generated test pattern (%dx%d)", *test_image.size)

    # --- Stage 1: Memory snapshot before load ---
    ram_before = _get_ram_used()
    vram_before = _get_vram_used()
    logger.info("RAM used: %.1f GB  |  VRAM used: %.1f GB", ram_before, vram_before)

    # --- Stage 2: Load pipeline ---
    logger.info("Loading pipeline from %s ...", MODEL_PATH)
    t0 = time.perf_counter()

    try:
        from diffusers import QwenImageLayeredPipeline

        pipe = QwenImageLayeredPipeline.from_pretrained(
            str(MODEL_PATH),
            torch_dtype=torch.bfloat16,
        )
        # ── Critical: sequential offload keeps only ONE transformer block on GPU ──
        pipe.enable_sequential_cpu_offload()
        # Optional: VAE tiling saves a bit more VRAM during decode
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    except torch.cuda.OutOfMemoryError:
        logger.critical("OOM during load — GPU VRAM insufficient")
        return 1
    except Exception as exc:
        logger.critical("Failed to load pipeline: %s", exc, exc_info=True)
        return 1

    load_sec = time.perf_counter() - t0
    ram_after_load = _get_ram_used()
    vram_after_load = _get_vram_used()
    logger.info("Loaded in %.1f s  |  RAM: %.1f → %.1f GB  |  VRAM: %.1f → %.1f GB",
                load_sec, ram_before, ram_after_load, vram_before, vram_after_load)

    # --- Stage 3: Inference ---
    logger.info("Running inference (layers=4, steps=50, resolution=640) ...")
    t1 = time.perf_counter()

    try:
        inputs = {
            "image": test_image.convert("RGBA").resize((640, 640)),
            "generator": torch.Generator(device="cuda").manual_seed(42),
            "true_cfg_scale": 4.0,
            "negative_prompt": " ",
            "num_inference_steps": 50,
            "num_images_per_prompt": 1,
            "layers": 4,
            "resolution": 640,
            "cfg_normalize": True,
            "use_en_prompt": True,
        }
        with torch.inference_mode():
            output = pipe(**inputs)

    except torch.cuda.OutOfMemoryError:
        logger.critical("OOM during inference — try fewer steps or smaller resolution")
        _cleanup(pipe)
        return 1
    except Exception as exc:
        logger.critical("Inference failed: %s", exc, exc_info=True)
        _cleanup(pipe)
        return 1

    infer_sec = time.perf_counter() - t1
    vram_peak = _get_vram_peak()
    logger.info("Inference: %.1f s  |  VRAM peak: %.1f GB", infer_sec, vram_peak)

    # --- Stage 4: Save results ---
    output_images = output.images[0]  # List[PIL.Image] — one RGBA per layer
    out_dir = Path("D:/loca_models/qwen_layered_test_output")
    out_dir.mkdir(exist_ok=True)
    for i, img in enumerate(output_images):
        path = out_dir / f"layer_{i}.png"
        img.save(str(path))
        logger.info("  Layer %d saved: %s (%dx%d)", i, path, *img.size)

    # --- Stage 5: Cleanup ---
    _cleanup(pipe)
    ram_end = _get_ram_used()
    vram_end = _get_vram_used()
    logger.info("After cleanup — RAM: %.1f GB  |  VRAM: %.1f GB", ram_end, vram_end)

    logger.info("✅ SUCCESS — %d layers extracted in %.1f s total", len(output_images), load_sec + infer_sec)
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_ram_used() -> float:
    import psutil
    return psutil.Process().memory_info().rss / (1024 ** 3)


def _get_vram_used() -> float:
    return torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0


def _get_vram_peak() -> float:
    return torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0


def _cleanup(pipe) -> None:
    """Release pipeline and VRAM."""
    if pipe is not None:
        try:
            pipe.to("cpu")
        except Exception:
            pass
        del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    sys.exit(main())
