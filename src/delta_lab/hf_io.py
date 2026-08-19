"""HuggingFace I/O utilities for the Delta Lab.

Provides streaming tensor access, atomic shard writing, and config/tokenizer
hashing for safetensors-based models (local or HF Hub).

Key design decisions:
  - Tensors are loaded one at a time via safetensors.safe_open, never all at
    once, to keep memory proportional to a single tensor.
  - Open file handles are cached per shard to avoid repeated file opens when
    multiple tensors live in the same shard file.
  - All writes use atomic rename: write to .tmp, then os.replace().
  - Post-write verification re-opens every shard and checks every tensor name
    and shape against the expected manifest.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

from .schemas import sha256_file

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_INDEX_FILENAME = "model.safetensors.index.json"
_SINGLE_FILENAME = "model.safetensors"
_SAFETENSORS_METADATA = {"format": "pt"}

# Files to download when resolving a HF Hub repo.
_HF_ALLOW_PATTERNS = [
    "*.safetensors",
    "*.safetensors.index.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "generation_config.json",
]


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def resolve_model_path(id_or_path: str, revision: Optional[str] = None,
                       cache_dir: Optional[str] = None) -> Path:
    """Resolve a model identifier to a local directory.

    If *id_or_path* points to an existing local directory it is returned
    directly.  Otherwise it is treated as a HuggingFace Hub repo id and
    downloaded via ``huggingface_hub.snapshot_download``.

    Args:
        id_or_path: Local directory path or HF Hub repo id (e.g.
            ``meta-llama/Llama-3.1-8B``).
        revision: Optional git revision for HF downloads.
        cache_dir: Optional cache directory for HF downloads.

    Returns:
        Path to the local model directory.

    Raises:
        FileNotFoundError: If the path does not exist and HF download fails.
    """
    p = Path(id_or_path)
    if p.is_dir():
        logger.info("Using local model directory: %s", p)
        return p

    # Treat as HF repo id -- import lazily so the module works without
    # huggingface_hub if only local paths are used.
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for downloading models from the Hub. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    logger.info("Downloading %s from HuggingFace Hub ...", id_or_path)
    local_dir = snapshot_download(
        repo_id=id_or_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=_HF_ALLOW_PATTERNS,
    )
    return Path(local_dir)


# ---------------------------------------------------------------------------
# Weight-map helpers
# ---------------------------------------------------------------------------

def load_weight_map(model_dir: "str | Path") -> Dict[str, str]:
    """Build a ``{tensor_name: shard_filename}`` mapping.

    If a ``model.safetensors.index.json`` exists, its ``weight_map`` is used.
    Otherwise, if a single ``model.safetensors`` exists, all tensor names in
    that file are mapped to it.

    Args:
        model_dir: Path to the model directory.

    Returns:
        Dictionary mapping every tensor name to its shard filename (relative
        to *model_dir*).

    Raises:
        FileNotFoundError: If neither an index file nor a single safetensors
            file is found.
    """
    model_dir = Path(model_dir)
    index_path = model_dir / _INDEX_FILENAME
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        return dict(index["weight_map"])

    single_path = model_dir / _SINGLE_FILENAME
    if single_path.exists():
        with safe_open(str(single_path), framework="pt") as f:
            return {name: _SINGLE_FILENAME for name in f.keys()}

    raise FileNotFoundError(
        f"No safetensors index or single safetensors file found in {model_dir}. "
        f"Expected {_INDEX_FILENAME} or {_SINGLE_FILENAME}."
    )


def get_shard_filenames(weight_map: Dict[str, str]) -> List[str]:
    """Return the unique, ordered list of shard filenames from a weight map."""
    seen: dict[str, None] = {}
    for fn in weight_map.values():
        seen.setdefault(fn, None)
    return list(seen.keys())


def get_tensor_names(weight_map: Dict[str, str]) -> List[str]:
    """Return all tensor names from a weight map, in insertion order."""
    return list(weight_map.keys())


# ---------------------------------------------------------------------------
# Streaming tensor reader
# ---------------------------------------------------------------------------

class SafetensorsReader:
    """Stream-read individual tensors from a (possibly sharded) safetensors
    model without loading the full checkpoint into memory.

    Usage::

        reader = SafetensorsReader(model_dir)
        for name in reader.tensor_names():
            tensor = reader.get_tensor(name)
            # ... process tensor ...
        reader.close()

    Or as a context manager::

        with SafetensorsReader(model_dir) as reader:
            tensor = reader.get_tensor("model.layers.0.self_attn.q_proj.weight")
    """

    def __init__(self, model_dir: Path | str) -> None:
        self._model_dir = Path(model_dir)
        self._weight_map = load_weight_map(self._model_dir)
        # Lazily-opened shard handles, keyed by shard filename.
        self._handles: Dict[str, Any] = {}
        # Cache shapes from opened handles.
        self._shape_cache: Dict[str, List[int]] = {}

    # -- public API --------------------------------------------------------

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def weight_map(self) -> Dict[str, str]:
        """Tensor-name -> shard-filename mapping."""
        return dict(self._weight_map)

    def tensor_names(self) -> List[str]:
        """Return all tensor names, preserving index order."""
        return list(self._weight_map.keys())

    def shard_filenames(self) -> List[str]:
        """Return unique shard filenames in order."""
        return get_shard_filenames(self._weight_map)

    def get_tensor(self, name: str, device: str = "cpu") -> torch.Tensor:
        """Load a single tensor by name.

        Args:
            name: Fully-qualified tensor name.
            device: Target device (``"cpu"`` or ``"cuda"``).

        Returns:
            The tensor on the requested device.

        Raises:
            KeyError: If the tensor name is not found in the weight map.
        """
        if name not in self._weight_map:
            raise KeyError(
                f"Tensor '{name}' not found. Available: "
                f"{list(self._weight_map.keys())[:5]}..."
            )
        handle = self._open_shard(self._weight_map[name])
        tensor = handle.get_tensor(name)
        if device != "cpu":
            tensor = tensor.to(device)
        return tensor

    def get_shape(self, name: str) -> List[int]:
        """Return the shape of a tensor without loading its data.

        This relies on the shard header (cheap) rather than reading data.
        """
        if name in self._shape_cache:
            return self._shape_cache[name]
        handle = self._open_shard(self._weight_map[name])
        shape = list(handle.get_slice(name).get_shape())
        self._shape_cache[name] = shape
        return shape

    def iter_tensors(self, device: str = "cpu") -> Iterator[Tuple[str, torch.Tensor]]:
        """Iterate over all ``(name, tensor)`` pairs, shard by shard.

        Iterating shard-by-shard is more I/O-friendly than random access
        because it reads each file sequentially.
        """
        for shard_fn in self.shard_filenames():
            handle = self._open_shard(shard_fn)
            for name in self._names_in_shard(shard_fn):
                tensor = handle.get_tensor(name)
                if device != "cpu":
                    tensor = tensor.to(device)
                yield name, tensor

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Release all open shard file handles."""
        # safe_open handles implement __exit__; we call it explicitly.
        for handle in self._handles.values():
            try:
                handle.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> "SafetensorsReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- internals ---------------------------------------------------------

    def _open_shard(self, shard_fn: str) -> Any:
        """Return a cached safe_open handle for the given shard file."""
        if shard_fn not in self._handles:
            path = str(self._model_dir / shard_fn)
            handle = safe_open(path, framework="pt")
            self._handles[shard_fn] = handle
        return self._handles[shard_fn]

    def _names_in_shard(self, shard_fn: str) -> List[str]:
        """Return tensor names that belong to a specific shard, in order."""
        return [n for n, s in self._weight_map.items() if s == shard_fn]


# ---------------------------------------------------------------------------
# Config / tokenizer loading and hashing
# ---------------------------------------------------------------------------

def load_config(model_dir: Path) -> Dict[str, Any]:
    """Load and return the parsed ``config.json``.

    Raises:
        FileNotFoundError: If config.json is missing.
    """
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def hash_config(model_dir: Path) -> str:
    """SHA-256 of ``config.json``."""
    return sha256_file(model_dir / "config.json")


_TOKENIZER_IDENTITY_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
]


def tokenizer_identity_files(model_dir: Path) -> List[Path]:
    """Return the list of tokenizer-related files that exist in *model_dir*."""
    return [model_dir / fn for fn in _TOKENIZER_IDENTITY_FILES
            if (model_dir / fn).exists()]


def hash_tokenizer_identity(model_dir: Path) -> str:
    """Compute a composite SHA-256 over all tokenizer identity files.

    The hash is order-deterministic (alphabetical filename order).  If no
    tokenizer files exist the empty-string SHA-256 is returned so callers
    always get a valid hex digest.
    """
    import hashlib
    h = hashlib.sha256()
    files = sorted(tokenizer_identity_files(model_dir), key=lambda p: p.name)
    if not files:
        return h.hexdigest()
    for fp in files:
        h.update(fp.name.encode("utf-8"))
        with open(fp, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Atomic shard writer
# ---------------------------------------------------------------------------

def write_safetensors_shard(
    tensors: Dict[str, torch.Tensor],
    path: Path | str,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Write a single safetensors shard with atomic rename.

    Writes to ``<path>.tmp`` then uses ``os.replace`` to atomically move it
    into place. This guarantees that ``path`` either contains a complete,
    valid shard or does not exist at all.

    Args:
        tensors: ``{name: tensor}`` dict to write.
        path: Final destination path.
        metadata: Extra metadata dict. The ``format`` key is always set to
            ``"pt"`` so that HF transformers can reload the file.
    """
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    merged_meta = dict(_SAFETENSORS_METADATA)
    if metadata:
        merged_meta.update(metadata)
    try:
        st_save_file(tensors, str(tmp_path), metadata=merged_meta)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        # Clean up the temp file on any failure.
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_safetensors_index(
    weight_map: Dict[str, str],
    tensor_shapes: Dict[str, List[int]],
    tensor_dtypes: Dict[str, torch.dtype],
    output_dir: Path,
) -> Path:
    """Write ``model.safetensors.index.json`` with atomic rename.

    Recomputes ``total_size`` from the provided shapes and dtypes rather than
    copying a stale value from a source index.

    Args:
        weight_map: ``{tensor_name: shard_filename}`` mapping.
        tensor_shapes: ``{tensor_name: shape_list}`` mapping.
        tensor_dtypes: ``{tensor_name: dtype}`` mapping.
        output_dir: Directory to write the index into.

    Returns:
        Path to the written index file.
    """
    total_size = 0
    for name, shape in tensor_shapes.items():
        numel = 1
        for dim in shape:
            numel *= dim
        dtype = tensor_dtypes.get(name, torch.float16)
        total_size += numel * _dtype_byte_size(dtype)

    index = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }

    index_path = output_dir / _INDEX_FILENAME
    tmp_path = index_path.with_suffix(index_path.suffix + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
        os.replace(str(tmp_path), str(index_path))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return index_path


def _dtype_byte_size(dtype: torch.dtype) -> int:
    """Return the byte size of a single element of the given dtype."""
    _map = {
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float32: 4,
        torch.float64: 8,
        torch.int8: 1,
        torch.uint8: 1,
        torch.int16: 2,
        torch.int32: 4,
        torch.int64: 8,
        torch.bool: 1,
    }
    return _map.get(dtype, 2)


def write_merged_checkpoint(
    shard_tensors: Dict[str, Dict[str, torch.Tensor]],
    output_dir: Path | str,
    tensor_dtypes: Optional[Dict[str, torch.dtype]] = None,
) -> Path:
    """Write a full merged checkpoint as sharded safetensors.

    Args:
        shard_tensors: ``{shard_filename: {tensor_name: tensor}}`` mapping.
            Each key is a shard filename (e.g. ``model-00001-of-00004.safetensors``)
            and each value is the dict of tensors for that shard.
        output_dir: Directory to write all shards and the index into.
        tensor_dtypes: Optional dtype mapping for index ``total_size``
            computation.  If not provided, dtypes are inferred from the
            tensors themselves.

    Returns:
        Path to the written index file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weight_map: Dict[str, str] = {}
    tensor_shapes: Dict[str, List[int]] = {}
    dtypes: Dict[str, torch.dtype] = {}

    for shard_fn, tensors in shard_tensors.items():
        shard_path = output_dir / shard_fn
        write_safetensors_shard(tensors, shard_path)
        for name, tensor in tensors.items():
            weight_map[name] = shard_fn
            tensor_shapes[name] = list(tensor.shape)
            dtypes[name] = tensor.dtype

    if tensor_dtypes:
        dtypes.update(tensor_dtypes)

    # Write the index file last -- only after all shards succeed.
    index_path = write_safetensors_index(weight_map, tensor_shapes, dtypes, output_dir)
    return index_path


# ---------------------------------------------------------------------------
# Post-write verification
# ---------------------------------------------------------------------------

def verify_checkpoint(
    output_dir: Path | str,
    expected_names: Sequence[str],
    expected_shapes: Dict[str, List[int]],
) -> List[str]:
    """Verify a written checkpoint by reopening every shard.

    Checks that:
      1. Every expected tensor name is present.
      2. Every tensor has the expected shape.
      3. No extra (unexpected) tensors exist.

    Args:
        output_dir: Directory containing the written shards and index.
        expected_names: All tensor names that should be present.
        expected_shapes: ``{name: shape}`` mapping for shape verification.

    Returns:
        List of error messages. Empty list means verification passed.
    """
    output_dir = Path(output_dir)
    errors: List[str] = []

    try:
        weight_map = load_weight_map(output_dir)
    except FileNotFoundError as exc:
        return [str(exc)]

    written_names = set(weight_map.keys())
    expected_set = set(expected_names)

    missing = expected_set - written_names
    extra = written_names - expected_set

    if missing:
        errors.append(f"Missing {len(missing)} tensors: {sorted(missing)[:5]}...")
    if extra:
        errors.append(f"Extra {len(extra)} tensors: {sorted(extra)[:5]}...")

    # Verify shapes by opening each shard.
    reader = SafetensorsReader(output_dir)
    try:
        for name in sorted(written_names & expected_set):
            try:
                actual_shape = reader.get_shape(name)
                expected_shape = expected_shapes.get(name)
                if expected_shape is not None and actual_shape != expected_shape:
                    errors.append(
                        f"Shape mismatch for '{name}': "
                        f"expected {expected_shape}, got {actual_shape}"
                    )
            except Exception as exc:
                errors.append(f"Error reading '{name}': {exc}")
    finally:
        reader.close()

    if errors:
        logger.warning("Checkpoint verification found %d issues", len(errors))
    else:
        logger.info("Checkpoint verification passed: %d tensors OK", len(expected_names))

    return errors


def stream_tensors(
    model_path: str,
    device: str = "cpu",
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Convenience: iterate (name, tensor) from a checkpoint path."""
    model_dir = resolve_model_path(model_path)
    with SafetensorsReader(model_dir) as reader:
        for name, tensor in reader.iter_tensors(device=device):
            yield name, tensor
