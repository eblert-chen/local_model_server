"""Image model registry — all local image generation models."""

from __future__ import annotations

from models.image.flux2_klein import Flux2KleinModel
from models.image.juggernaut import JuggernautXModel
from models.image.animagine import AnimagineXLModel
from models.image.hunyuan3 import HunyuanImage3Model, _load_state as _hunyuan_load_state

MODEL_REGISTRY: dict[str, type] = {
    "local-flux2-klein": Flux2KleinModel,
    "local-juggernaut-x": JuggernautXModel,
    "local-animagine-xl": AnimagineXLModel,
    "hunyuan-image-3.0": HunyuanImage3Model,
}

MAX_DIMS: dict[str, int] = {
    "local-flux2-klein": 1024,
    "local-juggernaut-x": 1216,
    "local-animagine-xl": 1024,
    "hunyuan-image-3.0": 2048,
}

LOAD_STATES: dict[str, dict[str, str]] = {
    "hunyuan-image-3.0": _hunyuan_load_state,
}
