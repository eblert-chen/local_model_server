"""HunyuanImage-3.0-Instruct local model.

Native multimodal autoregressive model loaded via init_empty_weights() +
safetensors mmap. Expert weights stay on disk and are paged in on-demand
by MoEPlanner, avoiding OOM on machines with less RAM than the 91 GB
checkpoint.

Only the transformer backbone + lm_head are loaded to GPU (~7 GB).
VAE, vision_model, and other image-processing modules stay on CPU to
leave headroom for expert weights, KV cache, and activations.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import sys
import threading
from typing import TYPE_CHECKING

import torch
from PIL import Image as PILImage, ImageDraw

from shared.base_model import force_cuda_cleanup, image_to_b64, make_oom_placeholder

if TYPE_CHECKING:
    from shared.mmap_expert_storage import MmapExpertStorage

logger = logging.getLogger(__name__)

LOCAL_MODELS_ROOT = os.getenv("LOCAL_MODELS_ROOT", "D:/loca_models")
DEFAULT_MODEL_PATH = os.getenv(
    "HUNYUAN_MODEL_PATH",
    f"{LOCAL_MODELS_ROOT}/HunyuanImage-3.0-Instruct-Distil-FP8-FlashInfer",
)

# Per-instance load-state tracking (module-level so server can read it)
_load_state: dict[str, str] = {}

# Only the vision model stays on CPU (~4 GB). It is only needed when
# the request includes conditional images, and the pipeline moves it to
# GPU on demand. VAE must stay on GPU because it decodes every output.
_CPU_PREFIXES = (
    "vision_model.",
    "vision_aligner.",
)


def _should_load_to_gpu(name: str) -> bool:
    return not name.startswith(_CPU_PREFIXES)


def _apply_runtime_patches():
    """Monkey-patches for transformers 5.x compatibility. Idempotent."""
    if getattr(_apply_runtime_patches, "_done", False):
        return

    from transformers.cache_utils import StaticLayer
    _orig_lazy_init = StaticLayer.lazy_initialization
    def _patched_lazy_init(self, key_states, value_states=None):
        if value_states is None:
            value_states = key_states
        return _orig_lazy_init(self, key_states, value_states)
    StaticLayer.lazy_initialization = _patched_lazy_init

    _apply_runtime_patches._done = True
    logger.debug("Runtime patches for transformers 5.x applied")


class HunyuanImage3Model:
    """HunyuanImage-3.0-Instruct — 8B MoE, 1.3B active params, native multimodal.

    Uses init_empty_weights + safetensors mmap to avoid loading the full
    91 GB checkpoint into CPU RAM. Expert weights are streamed from disk
    on-demand by MoEPlanner during inference. Non-transformer modules
    (VAE, vision) stay on CPU to conserve GPU memory.

    Does NOT inherit from LocalBaseModel because the loading strategy is
    fundamentally different (init_empty_weights + mmap vs from_pretrained).
    """

    model_name = "hunyuan-image-3.0"

    def __init__(self, model_path: str | None = None):
        self._model_path = model_path or DEFAULT_MODEL_PATH
        self._model: object | None = None
        self._mmap_storage: "MmapExpertStorage | None" = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._diff_infer_steps = int(os.getenv("HUNYUAN_DIFF_STEPS", "8"))
        self._steps = 25  # not used directly; kept for API compat
        self._guidance = 7.5  # not used directly; kept for API compat

    # ------------------------------------------------------------------
    # Public API (compatible with LocalBaseModel.generate signature)
    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        *,
        num_images: int = 1,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        **kwargs,
    ) -> list[dict]:
        try:
            self._ensure_loaded()
        except torch.cuda.OutOfMemoryError as exc:
            logger.error("OOM during Hunyuan load: %s", exc)
            force_cuda_cleanup()
            return [make_oom_placeholder(self.model_name, width, height, str(exc))]
        except Exception as exc:
            import traceback
            logger.error("Failed to load Hunyuan model: %s\n%s", exc, traceback.format_exc())
            return [make_oom_placeholder(self.model_name, width, height, str(exc))]

        loop = asyncio.get_running_loop()
        results: list[dict] = []

        for i in range(num_images):
            s = (seed or 0) + i
            try:
                img = await loop.run_in_executor(
                    None,
                    lambda: self._infer(prompt, s, **kwargs),
                )
                results.append({
                    "url": image_to_b64(img),
                    "model": self.model_name,
                    "seed": s,
                    "width": img.width,
                    "height": img.height,
                })
            except torch.cuda.OutOfMemoryError as exc:
                logger.error("OOM during Hunyuan inference: %s", exc)
                self._atomic_unload()
                force_cuda_cleanup()
                results.append(make_oom_placeholder(self.model_name, width, height, str(exc)))
            except Exception as exc:
                logger.error("Hunyuan inference failed: %s", exc)
                results.append(make_oom_placeholder(self.model_name, width, height, str(exc)))

        return results

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _infer(self, prompt: str, seed: int, **kwargs) -> PILImage.Image:
        input_images = kwargs.get("images", None)
        bot_task = kwargs.get("bot_task", "recaption")

        with self._infer_lock:
            cot_text, samples = self._model.generate_image(
                prompt=prompt,
                image=input_images,
                seed=seed,
                image_size="auto",
                use_system_prompt="en_unified",
                bot_task=bot_task,
                diff_infer_steps=self._diff_infer_steps,
                infer_align_image_size=bool(input_images),
            )
        if samples:
            return samples[0]
        return PILImage.new("RGB", (1024, 1024), color=(55, 55, 55))

    # ------------------------------------------------------------------
    # Lazy load — init_empty_weights + mmap
    # ------------------------------------------------------------------

    def _ensure_loaded(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            _load_state[self.model_name] = "loading"
            logger.info("Loading HunyuanImage-3.0 FP8 from %s (mmap mode) ...", self._model_path)

            if self._model_path not in sys.path:
                sys.path.insert(0, self._model_path)

            _apply_runtime_patches()

            # Monkey-patch torch.empty: PyTorch 2.11 requires tuple for *size,
            # but transformers' FP8 quantizer passes lists (moe_intermediate_size).
            _orig_empty = torch.empty
            def _patched_empty(*args, **kwargs_):
                new_args = tuple(
                    tuple(a) if isinstance(a, list) else a for a in args
                )
                return _orig_empty(*new_args, **kwargs_)
            torch.empty = _patched_empty

            try:
                from transformers import AutoConfig, AutoModelForCausalLM
                from accelerate import init_empty_weights

                from shared.mmap_expert_storage import MmapExpertStorage

                # 1. Load config and force eager MoE (no FlashInfer on Windows)
                config = AutoConfig.from_pretrained(
                    self._model_path, trust_remote_code=True
                )
                config.torch_dtype = None
                config.moe_impl = "eager"
                config._attn_implementation = "sdpa"

                # 2. Open mmap storage (expert weights stay on disk)
                mmap_storage = MmapExpertStorage(self._model_path)

                # 3. Create model skeleton on meta device (~zero RAM)
                with init_empty_weights():
                    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

                # 4. Load generation_config + patch prepare_inputs_for_generation
                from transformers import GenerationConfig
                gen_config = GenerationConfig.from_pretrained(
                    self._model_path, trust_remote_code=True
                )
                model.generation_config = gen_config
                self._patch_prepare_inputs(model)

                # 5. Load non-expert weights: transformer → GPU, rest → CPU
                self._load_non_expert_selective(model, mmap_storage)

                # 5b. Convert only real (non-meta) modules to BF16
                for mod in model.modules():
                    params = list(mod.parameters(recurse=False))
                    if params and all(p.device.type != "meta" for p in params):
                        mod.to(torch.bfloat16)

                # 6. Attach mmap-aware MoEPlanner to each MoE layer
                from shared.moe_planner import MoEPlanner
                for layer_idx, layer in enumerate(model.model.layers):
                    if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts'):
                        planner = MoEPlanner(layer_idx=layer_idx, mmap=mmap_storage)
                        layer.mlp.planner = planner
                        for expert_idx, expert in enumerate(layer.mlp.experts):
                            expert._planner_key_gate = f"e{expert_idx}_g"
                            expert._planner_key_down = f"e{expert_idx}_d"

                # 7. Load tokenizer
                model.load_tokenizer(self._model_path)

                model.eval()

                self._model = model
                self._mmap_storage = mmap_storage
                _load_state[self.model_name] = "loaded"
                logger.info("HunyuanImage-3.0 FP8 loaded successfully (mmap mode)")

            except Exception:
                _load_state[self.model_name] = "error"
                raise
            finally:
                torch.empty = _orig_empty

    @staticmethod
    def _patch_prepare_inputs(model):
        """Ensure prepare_inputs_for_generation includes ``use_cache`` in its
        output dict (required by transformers >= 5.x generation pipeline).

        Also neuters ``_validate_model_kwargs`` since this custom model passes
        extra kwargs that are not in the forward() signature.

        Also patches ``_update_model_kwargs_for_generation`` to preserve
        ``use_cache`` across generation steps.
        """
        # Patch 1: prepare_inputs_for_generation
        _orig_prepare = model.prepare_inputs_for_generation
        def _patched_prepare(self, *args, **kwargs):
            model_inputs = _orig_prepare(*args, **kwargs)
            if "use_cache" not in model_inputs:
                model_inputs["use_cache"] = kwargs.get("use_cache", True)
            return model_inputs
        model.prepare_inputs_for_generation = _patched_prepare.__get__(model, type(model))

        # Patch 2: _update_model_kwargs_for_generation — preserve use_cache
        _orig_update = model._update_model_kwargs_for_generation
        def _patched_update(self, outputs, model_kwargs, *args, **kwargs):
            updated = _orig_update(outputs, model_kwargs, *args, **kwargs)
            if "use_cache" in model_kwargs and "use_cache" not in updated:
                updated["use_cache"] = model_kwargs["use_cache"]
            return updated
        model._update_model_kwargs_for_generation = _patched_update.__get__(model, type(model))

        # Patch 3: neuter kwargs validation
        model._validate_model_kwargs = lambda *args, **kw: None

    def _load_non_expert_selective(self, model, mmap_storage):
        """Load non-expert tensors: transformer backbone → GPU, rest → CPU."""
        from accelerate.utils import set_module_tensor_to_device

        non_expert = sorted(mmap_storage.non_expert_keys)
        gpu_count = 0
        cpu_count = 0

        for name in non_expert:
            tensor = mmap_storage.get_tensor(name)

            # Cast: FP8 → BF16, everything else stays native
            if tensor.dtype == torch.float8_e4m3fn:
                tensor = tensor.to(torch.bfloat16)

            # Route to GPU or CPU
            if _should_load_to_gpu(name):
                tensor = tensor.to(device="cuda")
                set_module_tensor_to_device(model, name, "cuda", value=tensor)
                gpu_count += 1
            else:
                tensor = tensor.to(device="cpu")
                set_module_tensor_to_device(model, name, "cpu", value=tensor)
                cpu_count += 1

        logger.info(
            "Non-expert weights: %d → GPU, %d → CPU (expert tensors: %d on disk)",
            gpu_count, cpu_count, len(mmap_storage.expert_keys),
        )

    def _atomic_unload(self):
        model = self._model
        self._model = None
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self):
        logger.info("Unloading %s", self.model_name)
        self._atomic_unload()
        if self._mmap_storage is not None:
            self._mmap_storage.close()
            self._mmap_storage = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
