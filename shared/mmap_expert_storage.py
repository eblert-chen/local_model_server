"""Mmap-backed tensor storage for HunyuanImage-3.0 FP8 MoE checkpoint.

Keeps safetensors files open and returns mmap-backed CPU tensors on demand.
The OS page cache decides which portions are resident in RAM — we never
explicitly load the full 91 GB model into CPU memory.

Expert tensors are typically ~75 GB of the total and are accessed sparsely
(topk=8 of 64 experts per layer). Non-expert tensors (~7 GB) are loaded
once to GPU via ``set_module_tensor_to_device`` during model init.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from safetensors import safe_open

import torch

logger = logging.getLogger(__name__)

_EXPERT_KEY_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_and_up_proj|down_proj)\.(weight|weight_scale)$"
)


class MmapExpertStorage:
    """Open safetensors files and serve tensors via mmap."""

    def __init__(self, model_path: str):
        model_path = Path(model_path)
        index_path = model_path / "model.safetensors.index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Index not found: {index_path}")

        with open(index_path) as fh:
            index_data = json.load(fh)
        self._weight_map: dict[str, str] = index_data["weight_map"]
        self._total_size: int = index_data.get("metadata", {}).get("total_size", 0)

        self._handles: dict[str, object] = {}  # filename → safe_open handle
        self._model_path = model_path
        self._expert_keys: set[str] = set()
        self._non_expert_keys: set[str] = set()

        # Categorise keys
        for name in self._weight_map:
            if _EXPERT_KEY_RE.match(name):
                self._expert_keys.add(name)
            else:
                self._non_expert_keys.add(name)

        logger.info(
            "MmapExpertStorage: %d expert + %d non-expert tensors across %d shards (%.1f GB total)",
            len(self._expert_keys),
            len(self._non_expert_keys),
            len(set(self._weight_map.values())),
            self._total_size / (1024 ** 3),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def expert_keys(self) -> set[str]:
        return self._expert_keys

    @property
    def non_expert_keys(self) -> set[str]:
        return self._non_expert_keys

    def get_tensor(self, name: str) -> torch.Tensor:
        """Return a mmap-backed CPU tensor for *name*.

        The returned tensor is NOT copied — its storage lives in the
        mmap'd file and is paged in by the OS on access.
        """
        shard = self._weight_map.get(name)
        if shard is None:
            raise KeyError(f"Tensor '{name}' not found in weight map")

        sf = self._get_handle(shard)
        return sf.get_tensor(name)

    def get_expert_pair(
        self, layer_idx: int, expert_idx: int, proj_type: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (fp8_weight, scale) mmap-backed tensors for one expert projection.

        *proj_type* is ``"gate_and_up_proj"`` or ``"down_proj"``.
        """
        prefix = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_type}"
        w_name = f"{prefix}.weight"
        s_name = f"{prefix}.weight_scale"
        return self.get_tensor(w_name), self.get_tensor(s_name)

    def get_shard_for(self, name: str) -> str:
        return self._weight_map[name]

    def prewarm_experts(self, progress_callback=None):
        """Sequentially touch all expert tensors to warm the OS page cache.

        Iterates over all expert weight tensors in sorted order so the OS
        can read-ahead efficiently. Each tensor is accessed just enough to
        fault its pages into memory — no GPU copy, no dequantisation.
        """
        sorted_experts = sorted(self._expert_keys)
        total = len(sorted_experts)
        chunk_bytes = 0
        for i, name in enumerate(sorted_experts):
            tensor = self.get_tensor(name)
            # Access every 256th element to fault pages without reading
            # the entire tensor (which would blow CPU cache).
            step = max(1, tensor.numel() // 256)
            for j in range(0, tensor.numel(), step):
                tensor.view(-1)[j].item()
            chunk_bytes += tensor.numel() * tensor.element_size()
            if progress_callback and (i % 256 == 0 or i == total - 1):
                progress_callback(i, total, chunk_bytes)
        logger.info(
            "Prewarmed %d expert tensors (%.1f GB touched)",
            total, chunk_bytes / (1024 ** 3),
        )

    def close(self):
        for h in self._handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_handle(self, shard_name: str):
        if shard_name not in self._handles:
            shard_path = self._model_path / shard_name
            self._handles[shard_name] = safe_open(
                str(shard_path), framework="pt", device="cpu"
            )
        return self._handles[shard_name]
