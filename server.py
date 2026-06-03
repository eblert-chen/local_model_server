"""Local Model Server — FastAPI application.

Generic local model inference server. Currently serves image generation
models, but the architecture supports adding any model type (LLM, TTS,
embeddings, etc.) via the shared LocalBaseModel / registry pattern.

Endpoints:
  POST /api/v1/generate       — Generate images from a local model
  GET  /api/v1/health         — Health check
  GET  /api/v1/models         — List available models and their load states
  POST /api/v1/model/preload  — Trigger background model preload
  GET  /api/v1/model/load-state — Query a model's loading state

Usage:
  uvicorn server:app --host 0.0.0.0 --port 8100
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import config
from shared.base_model import LocalBaseModel

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("local-model-server")

# ---------------------------------------------------------------------------
# Model instance cache
# ---------------------------------------------------------------------------
_model_cache: dict[str, object] = {}
_cache_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Local Model Server starting up on %s:%d ...", config.host, config.port)
    yield
    # Unload all models on shutdown
    with _cache_lock:
        for key, instance in list(_model_cache.items()):
            if hasattr(instance, "unload"):
                try:
                    instance.unload()
                except Exception:
                    pass
    _model_cache.clear()
    logger.info("Local Model Server shut down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Local Model Server",
    description="Generic local GPU model inference server. Currently serving image models.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    model: str = Field(default="local-flux2-klein", description="Model key from /api/v1/models")
    num_images: int = Field(default=1, ge=1, le=4)
    width: int = Field(default=1024, ge=512, le=2048)
    height: int = Field(default=1024, ge=512, le=2048)
    seed: int | None = None
    num_inference_steps: int | None = Field(default=None, ge=1, le=100, description="Inference steps (uses model default if omitted)")
    guidance_scale: float | None = Field(default=None, ge=0.0, le=20.0, description="CFG guidance scale (uses model default if omitted)")
    negative_prompt: str | None = Field(default=None, max_length=2000, description="Negative prompt for models that support it")
    image: str | None = Field(default=None, description="Base64 image for img2img")
    strength: float = Field(default=0.8, ge=0.0, le=1.0, description="img2img denoising strength")
    ip_adapter_image: str | None = Field(default=None, description="Base64 reference image for IP-Adapter character consistency")
    ip_adapter_scale: float = Field(default=0.8, ge=0.0, le=1.5, description="IP-Adapter influence strength")
    face_id_image: str | None = Field(default=None, description="Base64 face reference for Face ID consistency")
    face_id_scale: float = Field(default=0.9, ge=0.0, le=1.5, description="Face ID influence strength")
    lora_path: str | None = Field(default=None, description="Path to LoRA .safetensors file for style/character")
    lora_scale: float = Field(default=0.75, ge=0.0, le=1.5, description="LoRA influence strength")


class GenerateResponse(BaseModel):
    images: list[dict]
    model: str
    elapsed_ms: float
    errors: list[dict] = []


class ScoreClipRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    image_url: str = Field(..., min_length=1)


class ScoreAestheticRequest(BaseModel):
    image_url: str = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

def _build_registry() -> dict:
    from models.image import MODEL_REGISTRY
    return dict(MODEL_REGISTRY)


def _get_or_create_model(model_key: str):
    with _cache_lock:
        if model_key in _model_cache:
            return _model_cache[model_key]
        registry = _build_registry()
        cls = registry.get(model_key)
        if cls is None:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model_key}")
        if callable(cls) and not isinstance(cls, type):
            instance = cls()
        else:
            instance = cls()
        _model_cache[model_key] = instance
        return instance


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/health")
async def health():
    return {"status": "healthy", "service": "local-model-server"}


@app.get("/api/v1/models")
async def list_models():
    """Return all registered models with their load states."""
    registry = _build_registry()
    result = {}
    for key in registry:
        state = "unloaded"
        # Check cached instance first
        with _cache_lock:
            inst = _model_cache.get(key)
        if inst is not None:
            if hasattr(inst, "_pipe") and inst._pipe is not None:
                state = "loaded"
            elif hasattr(inst, "_model") and inst._model is not None:
                state = "loaded"
            else:
                state = "loading"

        # Check module-level state (Hunyuan has its own tracking)
        from models.image import LOAD_STATES
        if key in LOAD_STATES:
            mod_state = LOAD_STATES[key].get(key)
            if mod_state:
                state = mod_state

        result[key] = {
            "model": key,
            "state": state,
            "max_dim": _get_max_dim(key),
        }
    return {"models": result}


@app.post("/api/v1/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    t0 = time.perf_counter()

    # Clamp resolution
    max_dim = _get_max_dim(req.model)
    width = min(req.width, max_dim)
    height = min(req.height, max_dim)

    instance = _get_or_create_model(req.model)

    kwargs: dict = {}
    if req.num_inference_steps is not None:
        kwargs["num_inference_steps"] = req.num_inference_steps
    if req.guidance_scale is not None:
        kwargs["guidance_scale"] = req.guidance_scale
    if req.negative_prompt:
        kwargs["negative_prompt"] = req.negative_prompt
    if req.image:
        kwargs["image"] = req.image
        kwargs["strength"] = req.strength
    if req.ip_adapter_image:
        kwargs["ip_adapter_image"] = req.ip_adapter_image
        kwargs["ip_adapter_scale"] = req.ip_adapter_scale
    if req.face_id_image:
        kwargs["face_id_image"] = req.face_id_image
        kwargs["face_id_scale"] = req.face_id_scale
    if req.lora_path:
        kwargs["lora_path"] = req.lora_path
        kwargs["lora_scale"] = req.lora_scale

    try:
        images = await instance.generate(
            req.prompt,
            num_images=req.num_images,
            width=width,
            height=height,
            seed=req.seed,
            **kwargs,
        )
    except Exception as exc:
        logger.exception("Generation failed for model %s", req.model)
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed = (time.perf_counter() - t0) * 1000
    return GenerateResponse(
        images=images,
        model=req.model,
        elapsed_ms=round(elapsed, 2),
        errors=[img for img in images if img.get("seed") is None],
    )


@app.post("/api/v1/model/preload")
async def preload_model(payload: dict):
    """Trigger background preloading of a model. Returns immediately."""
    model_key = payload.get("model", "")
    if not model_key:
        raise HTTPException(status_code=400, detail="model is required")

    def _preload():
        try:
            _get_or_create_model(model_key)
        except Exception as exc:
            logger.error("Preload failed for %s: %s", model_key, exc)

    thread = threading.Thread(target=_preload, daemon=True)
    thread.start()
    return {"status": "preloading", "model": model_key}


@app.get("/api/v1/model/load-state")
async def model_load_state(model: str = ""):
    """Query the loading state of a model."""
    if not model:
        raise HTTPException(status_code=400, detail="model query param required")

    # Check module-level state first (for Hunyuan)
    from models.image import LOAD_STATES
    if model in LOAD_STATES:
        st = LOAD_STATES[model].get(model)
        if st:
            return {"model": model, "state": st}

    # Check cached instance
    with _cache_lock:
        inst = _model_cache.get(model)
    if inst is not None:
        if hasattr(inst, "_pipe") and inst._pipe is not None:
            return {"model": model, "state": "loaded"}
        if hasattr(inst, "_model") and inst._model is not None:
            return {"model": model, "state": "loaded"}
        return {"model": model, "state": "loading"}

    return {"model": model, "state": "unloaded"}


def _get_max_dim(model_key: str) -> int:
    from models.image import MAX_DIMS
    return MAX_DIMS.get(model_key, 2048)


# ---------------------------------------------------------------------------
# Scoring endpoints (CLIP + Aesthetic)
# ---------------------------------------------------------------------------

@app.post("/api/v1/score/clip")
async def score_clip(req: ScoreClipRequest):
    from models.scorer.clip_scorer import score_clip as _clip_score
    score = await _clip_score(req.prompt, req.image_url)
    return {"score": score}


@app.post("/api/v1/score/aesthetic")
async def score_aesthetic(req: ScoreAestheticRequest):
    from models.scorer.clip_scorer import score_aesthetic as _aesthetic_score
    score = await _aesthetic_score(req.image_url)
    return {"score": score}


# ---------------------------------------------------------------------------
# Main entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host=config.host, port=config.port, reload=False)
