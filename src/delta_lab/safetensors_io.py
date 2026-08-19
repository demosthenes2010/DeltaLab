"""Safetensors I/O helpers shared across P17 experiment scripts.

Thin convenience layer over ``delta_lab.hf_io`` for shard-map resolution
and single-tensor loading.  The directory-scan fallback (path 3) handles
model dirs that ship without an index file.

For new code, prefer importing directly from ``delta_lab.hf_io`` or
``delta_lab.model_io``.  This module exists for backward compatibility
with P17 geometry scripts.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import torch
from safetensors import safe_open

from .hf_io import load_weight_map as _hf_load_weight_map


def load_weight_map(model_dir: str | Path) -> Dict[str, str]:
    """Return {tensor_name: shard_filename} for a safetensors model directory.

    Resolution order:
      1. ``model.safetensors.index.json`` -- multi-shard layout (via hf_io).
      2. Single ``model.safetensors`` file -- all keys map to it (via hf_io).
      3. Scan for any ``.safetensors`` files and build a merged map.

    Raises ``FileNotFoundError`` if no safetensors files are found.
    """
    model_dir = Path(model_dir)

    # Paths 1 and 2: delegated to hf_io's canonical implementation.
    try:
        return _hf_load_weight_map(model_dir)
    except FileNotFoundError:
        pass

    # Path 3: scan directory for any .safetensors files (fallback for
    # non-standard layouts without an index file).
    weight_map: Dict[str, str] = {}
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(str(model_dir / fn), framework="pt") as f:
                for k in f.keys():
                    weight_map[k] = fn
    if weight_map:
        return weight_map

    raise FileNotFoundError(f"No safetensors files in {model_dir}")


def find_shard_path(model_dir: str | Path, tensor_name: str) -> str:
    """Return the full path to the shard file containing ``tensor_name``.

    Uses ``load_weight_map`` internally.  Raises ``KeyError`` if the
    tensor is not found in any shard.
    """
    model_dir = Path(model_dir)
    wmap = load_weight_map(model_dir)
    shard = wmap.get(tensor_name)
    if shard is None:
        raise KeyError(f"{tensor_name} not found in {model_dir}")
    return str(model_dir / shard)


def load_tensor(
    model_dir: str | Path,
    tensor_name: str,
    *,
    dtype: Optional[torch.dtype] = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Load a single tensor from a safetensors model directory.

    Parameters
    ----------
    model_dir:
        Path to model directory containing safetensors files.
    tensor_name:
        Fully-qualified tensor name (e.g. ``"lm_head.weight"``).
    dtype:
        If set, cast the tensor to this dtype after loading.
    device:
        Device string for safetensors load (default ``"cpu"``).
    """
    shard_path = find_shard_path(model_dir, tensor_name)
    with safe_open(shard_path, framework="pt", device=device) as f:
        t = f.get_tensor(tensor_name)
    if dtype is not None:
        t = t.to(dtype)
    return t
