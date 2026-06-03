"""Minimal BF16 workspace manager for MoE inference.

Manages transient BF16 weight materialization from FP8 storage.
No persistent cache — weights are cast on first access within a layer
and released at layer boundary so the CUDA allocator reuses the same blocks.

When an ``MmapExpertStorage`` reference is provided, expert weights are
loaded on-demand from mmap-backed safetensors files instead of from
``nn.Linear.weight``. This avoids loading the full 91 GB checkpoint
into CPU RAM.

Lifecycle:
    planner = MoEPlanner(layer_idx=idx, mmap=mmap_storage)
    for each active expert in layer:
        w = planner.get_weight(expert.gate_and_up_proj, key)
        # ... F.linear(x, w) ...
    planner.end_layer()   # release all BF16 for this layer
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from shared.mmap_expert_storage import MmapExpertStorage

logger = logging.getLogger(__name__)


class MoEPlanner:
    """Minimal MoE memory planner — BF16 workspace pool with explicit release."""

    def __init__(self, layer_idx: int = 0, mmap: "MmapExpertStorage | None" = None):
        self.layer_idx = layer_idx
        self._mmap = mmap
        self._bf16_weights: dict[str, torch.Tensor] = {}
        self._active_keys: set[str] = set()
        self._alloc_count: dict[str, int] = {}
        self._total_forwards: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_weight(self, linear: nn.Linear, key: str) -> torch.Tensor:
        """Return BF16 weight for *linear*, casting from FP8 on first access.

        When mmap storage is attached, loads FP8 weight from disk on cache
        miss and dequantises to BF16 on GPU.  Otherwise falls back to the
        tensor stored in *linear.weight* (legacy from_pretrained path).
        """
        if key in self._bf16_weights:
            return self._bf16_weights[key]

        if self._mmap is not None:
            w = self._load_from_mmap(key)
        else:
            w = linear.weight
            if w.dtype == torch.float8_e4m3fn:
                w = w.to(torch.bfloat16)

        self._bf16_weights[key] = w
        self._active_keys.add(key)
        self._alloc_count[key] = self._alloc_count.get(key, 0) + 1
        return w

    def end_layer(self):
        """Release all BF16 workspace tensors for the current layer pass.

        Deletes every cached tensor so the CUDA caching allocator can reuse
        the underlying blocks for the next layer's allocations of the same size.
        Does NOT call torch.cuda.empty_cache() — the allocator is trusted to
        recycle blocks without a full cache purge.
        """
        for key in list(self._bf16_weights.keys()):
            del self._bf16_weights[key]
        self._active_keys.clear()
        self._total_forwards += 1

    # ------------------------------------------------------------------
    # Introspection (debug / logging only)
    # ------------------------------------------------------------------

    @property
    def active_count(self) -> int:
        return len(self._active_keys)

    @property
    def total_allocs(self) -> int:
        return sum(self._alloc_count.values())

    def stats(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "active_weights": self.active_count,
            "total_allocs": self.total_allocs,
            "total_forwards": self._total_forwards,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_from_mmap(self, key: str) -> torch.Tensor:
        """Parse planner key, load FP8 pair from mmap, dequantise to BF16.

        Dequantisation runs entirely on CPU to avoid the FP8 → GPU transfer
        which has poor support on Windows / consumer GPUs. Only the final
        BF16 weight is copied to CUDA.
        """
        assert self._mmap is not None

        expert_idx = int(key[1:].split("_")[0])
        proj_type = "gate_and_up_proj" if key.endswith("_g") else "down_proj"

        fp8_cpu, scale_cpu = self._mmap.get_expert_pair(
            self.layer_idx, expert_idx, proj_type
        )

        # Dequantise on CPU: FP8 → FP32 × scale → BF16
        w = (fp8_cpu.float() * scale_cpu).to(torch.bfloat16).to(device="cuda")
        return w
