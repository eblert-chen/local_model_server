"""Server configuration — all paths and defaults via environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    host: str = os.getenv("LOCAL_MODEL_HOST", "0.0.0.0")
    port: int = int(os.getenv("LOCAL_MODEL_PORT", "8100"))
    models_root: str = os.getenv("LOCAL_MODELS_ROOT", "D:/loca_models")

    # Per-model paths
    flux2_klein_path: str = field(default_factory=lambda: os.getenv(
        "LOCAL_FLUX2_KLEIN_PATH",
        f"{os.getenv('LOCAL_MODELS_ROOT', 'D:/loca_models')}/flux2-klein",
    ))
    juggernaut_x_path: str = field(default_factory=lambda: os.getenv(
        "LOCAL_JUGGERNAUT_X_PATH",
        f"{os.getenv('LOCAL_MODELS_ROOT', 'D:/loca_models')}/juggernaut-x-v10",
    ))
    animagine_xl_path: str = field(default_factory=lambda: os.getenv(
        "LOCAL_ANIMAGINE_XL_PATH",
        f"{os.getenv('LOCAL_MODELS_ROOT', 'D:/loca_models')}/animagine-xl-4.0",
    ))
    hunyuan_path: str = field(default_factory=lambda: os.getenv(
        "HUNYUAN_MODEL_PATH",
        f"{os.getenv('LOCAL_MODELS_ROOT', 'D:/loca_models')}/HunyuanImage-3.0-Instruct-Distil-FP8-FlashInfer",
    ))
    hunyuan_diff_steps: int = int(os.getenv("HUNYUAN_DIFF_STEPS", "8"))


config = Config()
