"""Profile Qwen-Image-Layered with different offload strategies.

Compares:
  1. enable_sequential_cpu_offload() — current approach (slow but safe)
  2. enable_model_cpu_offload()      — transformer stays on GPU during denoising
  3. pipe.to("cuda")                  — everything on GPU (fastest, may OOM)

Usage:
    python test_qwen_offload_strategies.py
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
logger = logging.getLogger("offload-test")

MODEL_PATH = Path("D:/loca_models/qwen-image-layered-fp8")
TEST_IMAGE_PATH = Path("D:/loca_models/qwen_layered_test_output/test_input.png")


def ram_gb() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 3)


def vram_gb() -> float:
    return torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0


def vram_peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0


def reset_vram_stats():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def cleanup(pipe):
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


def make_test_image() -> Image.Image:
    img = Image.new("RGBA", (800, 600), color=(40, 40, 80, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([(100, 100), (350, 350)], fill=(220, 60, 60, 255))
    draw.rectangle([(420, 180), (680, 480)], fill=(60, 200, 80, 255))
    return img


# ═══════════════════════════════════════════════════════════════════════
# Strategy 1: sequential_cpu_offload (current approach — baseline)
# ═══════════════════════════════════════════════════════════════════════

def test_sequential() -> dict | None:
    """Current approach: enable_sequential_cpu_offload()."""
    from diffusers import QwenImageLayeredPipeline

    logger.info("=" * 60)
    logger.info("TEST 1: enable_sequential_cpu_offload() [BASELINE]")
    logger.info("=" * 60)

    reset_vram_stats()

    t_load = time.perf_counter()
    pipe = QwenImageLayeredPipeline.from_pretrained(
        str(MODEL_PATH), torch_dtype=torch.bfloat16,
    )
    load_sec = time.perf_counter() - t_load
    logger.info("Load: %.1f s | RAM: %.1f GB | VRAM: %.1f GB", load_sec, ram_gb(), vram_gb())

    # Encode prompt
    t_enc = time.perf_counter()
    pipe.text_encoder.to("cuda")
    prompt_embeds, prompt_mask = pipe.encode_prompt(
        "Decompose this image into separate layers",
        device=pipe.device, num_images_per_prompt=1,
    )
    neg_embeds, neg_mask = pipe.encode_prompt(
        " ", device=pipe.device, num_images_per_prompt=1,
    )
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    enc_sec = time.perf_counter() - t_enc
    logger.info("Encode: %.1f s | VRAM: %.1f GB", enc_sec, vram_gb())

    # Free text_encoder to save RAM
    te_dtype = pipe.text_encoder.dtype
    try:
        pipe.text_encoder.to("cpu")
    except Exception:
        pass
    del pipe.text_encoder

    class Stub:
        dtype = te_dtype
    pipe.text_encoder = Stub()
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("After free text_encoder | RAM: %.1f GB | VRAM: %.1f GB", ram_gb(), vram_gb())

    # Apply sequential offload
    reset_vram_stats()
    pipe.enable_sequential_cpu_offload()
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    # Inference — only 5 steps for profiling
    test_image = make_test_image()
    logger.info("Running inference (5 steps, 2 layers, 640px)...")
    t_infer = time.perf_counter()

    try:
        with torch.inference_mode():
            output = pipe(
                image=test_image.resize((640, 640)).convert("RGBA"),
                prompt="Decompose this image into separate layers",
                negative_prompt=None,
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_mask,
                negative_prompt_embeds=neg_embeds,
                negative_prompt_embeds_mask=neg_mask,
                true_cfg_scale=4.0,
                num_inference_steps=5,
                num_images_per_prompt=1,
                layers=2,
                resolution=640,
                cfg_normalize=True,
                generator=torch.Generator(device="cuda").manual_seed(42),
            )
        infer_sec = time.perf_counter() - t_infer
        vram_pk = vram_peak_gb()
        logger.info("✅ SEQUENTIAL: %.1f s | VRAM peak: %.1f GB", infer_sec, vram_pk)
        # Project full run: 50 steps / 5 steps * infer_sec
        projected = infer_sec * (50 / 5)
        logger.info("   Projected full run (50 steps): %.0f s (%.1f min)", projected, projected / 60)

        result = {"strategy": "sequential", "infer_5steps_sec": infer_sec,
                   "projected_full_sec": projected, "vram_peak_gb": vram_pk}
        cleanup(pipe)
        return result
    except torch.cuda.OutOfMemoryError:
        logger.error("❌ SEQUENTIAL OOM!")
        cleanup(pipe)
        return None


# ═══════════════════════════════════════════════════════════════════════
# Strategy 2: model_cpu_offload (transformer stays on GPU during denoising)
# ═══════════════════════════════════════════════════════════════════════

def test_model_offload() -> dict | None:
    """Proposed optimization: enable_model_cpu_offload()."""
    from diffusers import QwenImageLayeredPipeline

    logger.info("=" * 60)
    logger.info("TEST 2: enable_model_cpu_offload() [TARGET]")
    logger.info("=" * 60)

    reset_vram_stats()

    t_load = time.perf_counter()
    pipe = QwenImageLayeredPipeline.from_pretrained(
        str(MODEL_PATH), torch_dtype=torch.bfloat16,
    )
    load_sec = time.perf_counter() - t_load
    logger.info("Load: %.1f s | RAM: %.1f GB | VRAM: %.1f GB", load_sec, ram_gb(), vram_gb())

    # Encode prompt
    t_enc = time.perf_counter()
    pipe.text_encoder.to("cuda")
    prompt_embeds, prompt_mask = pipe.encode_prompt(
        "Decompose this image into separate layers",
        device=pipe.device, num_images_per_prompt=1,
    )
    neg_embeds, neg_mask = pipe.encode_prompt(
        " ", device=pipe.device, num_images_per_prompt=1,
    )
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    enc_sec = time.perf_counter() - t_enc
    logger.info("Encode: %.1f s | VRAM: %.1f GB", enc_sec, vram_gb())

    # Free text_encoder to save RAM
    te_dtype = pipe.text_encoder.dtype
    try:
        pipe.text_encoder.to("cpu")
    except Exception:
        pass
    del pipe.text_encoder

    class Stub:
        dtype = te_dtype
    pipe.text_encoder = Stub()
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("After free text_encoder | RAM: %.1f GB | VRAM: %.1f GB", ram_gb(), vram_gb())

    # KEY CHANGE: model_cpu_offload instead of sequential
    reset_vram_stats()
    pipe.enable_model_cpu_offload()
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    test_image = make_test_image()
    logger.info("Running inference (5 steps, 2 layers, 640px)...")
    t_infer = time.perf_counter()
    vram_after_offload = vram_gb()

    try:
        with torch.inference_mode():
            output = pipe(
                image=test_image.resize((640, 640)).convert("RGBA"),
                prompt="Decompose this image into separate layers",
                negative_prompt=None,
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_mask,
                negative_prompt_embeds=neg_embeds,
                negative_prompt_embeds_mask=neg_mask,
                true_cfg_scale=4.0,
                num_inference_steps=5,
                num_images_per_prompt=1,
                layers=2,
                resolution=640,
                cfg_normalize=True,
                generator=torch.Generator(device="cuda").manual_seed(42),
            )
        infer_sec = time.perf_counter() - t_infer
        vram_pk = vram_peak_gb()
        logger.info("✅ MODEL_OFFLOAD: %.1f s | VRAM peak: %.1f GB", infer_sec, vram_pk)
        projected = infer_sec * (50 / 5)
        logger.info("   Projected full run (50 steps): %.0f s (%.1f min)", projected, projected / 60)
        logger.info("   Speedup vs sequential: %.1fx", 0 if infer_sec == 0 else (
            _last_sequential_time / infer_sec if '_last_sequential_time' in dir() else 'N/A'))

        result = {"strategy": "model_offload", "infer_5steps_sec": infer_sec,
                   "projected_full_sec": projected, "vram_peak_gb": vram_pk}
        cleanup(pipe)
        return result
    except torch.cuda.OutOfMemoryError:
        logger.error("❌ MODEL_OFFLOAD OOM at VRAM: %.1f GB peak", vram_peak_gb())
        cleanup(pipe)
        return None


# ═══════════════════════════════════════════════════════════════════════
# Strategy 3: pipe.to("cuda") — everything on GPU (fastest, highest risk)
# ═══════════════════════════════════════════════════════════════════════

def test_gpu_direct() -> dict | None:
    """Aggressive: everything on GPU."""
    from diffusers import QwenImageLayeredPipeline

    logger.info("=" * 60)
    logger.info("TEST 3: pipe.to('cuda') [AGGRESSIVE]")
    logger.info("=" * 60)

    reset_vram_stats()

    t_load = time.perf_counter()
    pipe = QwenImageLayeredPipeline.from_pretrained(
        str(MODEL_PATH), torch_dtype=torch.bfloat16,
    )
    load_sec = time.perf_counter() - t_load
    logger.info("Load: %.1f s | RAM: %.1f GB | VRAM: %.1f GB", load_sec, ram_gb(), vram_gb())

    # Encode prompt
    t_enc = time.perf_counter()
    pipe.text_encoder.to("cuda")
    prompt_embeds, prompt_mask = pipe.encode_prompt(
        "Decompose this image into separate layers",
        device=pipe.device, num_images_per_prompt=1,
    )
    neg_embeds, neg_mask = pipe.encode_prompt(
        " ", device=pipe.device, num_images_per_prompt=1,
    )
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    enc_sec = time.perf_counter() - t_enc
    logger.info("Encode: %.1f s | VRAM: %.1f GB", enc_sec, vram_gb())

    # Free text_encoder
    te_dtype = pipe.text_encoder.dtype
    try:
        pipe.text_encoder.to("cpu")
    except Exception:
        pass
    del pipe.text_encoder

    class Stub:
        dtype = te_dtype
    pipe.text_encoder = Stub()
    gc.collect()
    torch.cuda.empty_cache()

    # Move everything else to GPU
    reset_vram_stats()
    try:
        pipe.to("cuda")
        logger.info("pipe.to('cuda') OK | VRAM: %.1f GB", vram_gb())
    except torch.cuda.OutOfMemoryError:
        logger.error("❌ pipe.to('cuda') OOM — model too large for 24GB")
        cleanup(pipe)
        return None

    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    test_image = make_test_image()
    logger.info("Running inference (5 steps, 2 layers, 640px)...")
    t_infer = time.perf_counter()

    try:
        with torch.inference_mode():
            output = pipe(
                image=test_image.resize((640, 640)).convert("RGBA"),
                prompt="Decompose this image into separate layers",
                negative_prompt=None,
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_mask,
                negative_prompt_embeds=neg_embeds,
                negative_prompt_embeds_mask=neg_mask,
                true_cfg_scale=4.0,
                num_inference_steps=5,
                num_images_per_prompt=1,
                layers=2,
                resolution=640,
                cfg_normalize=True,
                generator=torch.Generator(device="cuda").manual_seed(42),
            )
        infer_sec = time.perf_counter() - t_infer
        vram_pk = vram_peak_gb()
        logger.info("✅ GPU_DIRECT: %.1f s | VRAM peak: %.1f GB", infer_sec, vram_pk)
        projected = infer_sec * (50 / 5)
        logger.info("   Projected full run (50 steps): %.0f s (%.1f min)", projected, projected / 60)

        result = {"strategy": "gpu_direct", "infer_5steps_sec": infer_sec,
                   "projected_full_sec": projected, "vram_peak_gb": vram_pk}
        cleanup(pipe)
        return result
    except torch.cuda.OutOfMemoryError:
        logger.error("❌ GPU_DIRECT OOM during inference at VRAM: %.1f GB peak", vram_peak_gb())
        cleanup(pipe)
        return None


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main() -> int:
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print()

    results = {}

    # Test 1: Baseline
    r1 = test_sequential()
    results['sequential'] = r1

    # Test 2: Target optimization
    r2 = test_model_offload()
    results['model_offload'] = r2

    # Test 3: Aggressive
    r3 = test_gpu_direct()
    results['gpu_direct'] = r3

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, r in results.items():
        if r:
            print(f"  {name:20s}  5-step: {r['infer_5steps_sec']:5.1f}s  "
                  f"projected 50-step: {r['projected_full_sec']:6.0f}s ({r['projected_full_sec']/60:4.1f}min)  "
                  f"VRAM peak: {r['vram_peak_gb']:.1f}GB")
        else:
            print(f"  {name:20s}  ❌ FAILED (OOM)")
    print()

    # If model_offload works, show the expected improvement
    if results.get('model_offload') and results.get('sequential'):
        seq = results['sequential']['projected_full_sec']
        mo = results['model_offload']['projected_full_sec']
        speedup = seq / mo if mo > 0 else float('inf')
        print(f"model_offload vs sequential: {speedup:.1f}x faster")
        print(f"  15min → {mo/60:.1f} min")
    if results.get('gpu_direct') and results.get('sequential'):
        seq = results['sequential']['projected_full_sec']
        gd = results['gpu_direct']['projected_full_sec']
        speedup = seq / gd if gd > 0 else float('inf')
        print(f"gpu_direct vs sequential: {speedup:.1f}x faster")

    return 0


if __name__ == "__main__":
    sys.exit(main())
