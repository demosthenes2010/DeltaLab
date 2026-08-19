"""Shared model-loading and delta-tensor utilities for P17+ scripts.

Thin wrappers around ``delta_lab.hf_io`` with HF-token plumbing,
delta computation, and the BMC-Lite stream-interpolation pattern
extracted for reuse.

All new scripts should use ``load_model()`` rather than importing
transformers directly. This centralizes cache handling, token
management, and device placement.

Usage::

    from delta_lab.model_io import download_or_cache, load_delta_tensors

    base_dir = download_or_cache("meta-llama/Llama-3.1-8B-Instruct")
    deltas = load_delta_tensors(base_dir, donor_dir)

    # Standardized model loading for inference:
    from delta_lab.model_io import load_model, load_tokenizer

    result = load_model("meta-llama/Llama-3.1-8B-Instruct")
    result.model, result.tokenizer, result.device, result.model_path

    # Tokenizer-only (for scoring without loading weights):
    tokenizer = load_tokenizer("meta-llama/Llama-3.1-8B-Instruct")
"""
from __future__ import annotations

import gc
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .hf_io import SafetensorsReader, load_weight_map, resolve_model_path

logger = logging.getLogger(__name__)

# Files to copy from base when materializing an interpolated checkpoint.
_COPY_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
]


def _resolve_hf_token(
    token: Optional[str] = None,
    env_var: str = "HF_TOKEN",
) -> Optional[str]:
    """Resolve an HF token from explicit value, env var, or None.

    Priority: explicit *token* arg > ``HF_TOKEN`` env var > ``None``.
    """
    if token is not None:
        return token
    return os.environ.get(env_var)


def download_or_cache(
    repo_or_path: str,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
    revision: Optional[str] = None,
) -> Path:
    """Download a HF model (or resolve a local path) and return its directory.

    Wraps ``hf_io.resolve_model_path`` with HF-token injection.

    Args:
        repo_or_path: HF repo id or local directory path.
        cache_dir: Optional download cache directory.
        token: HF auth token. Falls back to ``HF_TOKEN`` env var.
        revision: Optional git revision for HF downloads.

    Returns:
        Path to the model directory on disk.
    """
    resolved_token = _resolve_hf_token(token)
    if resolved_token:
        os.environ.setdefault("HF_TOKEN", resolved_token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", resolved_token)
    return resolve_model_path(repo_or_path, revision=revision, cache_dir=cache_dir)


@dataclass
class LoadedModel:
    """Container for a model + tokenizer loaded by :func:`load_model`.

    Attributes:
        model: The loaded ``AutoModelForCausalLM`` instance (set to
            eval mode with gradients disabled).
        tokenizer: The loaded ``AutoTokenizer`` with ``pad_token`` set
            to ``eos_token`` when absent.
        device: The effective device string used for ``device_map``.
        model_path: The original ``model_path`` argument (HuggingFace
            repo id or local path) for provenance tracking.
    """

    model: Any
    tokenizer: Any
    device: str
    model_path: str


def load_model(
    model_path: str,
    *,
    device: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    max_memory: Optional[Dict[str, Union[str, int]]] = None,
    trust_remote_code: bool = False,
) -> LoadedModel:
    """Load a HuggingFace causal-LM model and tokenizer for inference.

    Centralizes the model-loading boilerplate that many scripts
    duplicate inline. Handles HF token resolution from the environment,
    aggressive CUDA cache clearing before load (prevents the
    ``device_map="auto"`` CPU-offload trap), and pad-token fixup.

    A separate function with a similar name exists in
    ``delta_lab.eval_runner`` with a different signature and is tightly
    coupled to the harness pipeline (string-typed dtype, SDPA env
    toggles, use_cache overrides, etc.). This function is the
    general-purpose replacement for scripts that roll their own
    ``from transformers import ...`` loading block.

    Args:
        model_path: HuggingFace repo id (e.g.
            ``"meta-llama/Llama-3.1-8B-Instruct"``) or a local
            filesystem path. HF downloads use the token resolved by
            :func:`_resolve_hf_token`.
        device: Device-map string passed to
            ``AutoModelForCausalLM.from_pretrained``. Common values:
            ``"auto"`` (let HF decide), ``"cuda:0"`` (explicit single
            GPU), ``"cpu"``. **Caution:** ``"auto"`` can silently
            CPU-offload when VRAM looks full due to PyTorch's caching
            allocator; the function clears the cache before load, but
            ``"cuda:0"`` is safer after unloading a prior model.
            Defaults to ``"auto"``.
        dtype: ``torch.dtype`` for model weights. Project standard is
            ``torch.bfloat16``. Defaults to ``torch.bfloat16``.
        max_memory: Optional per-device memory budget dict passed to
            ``from_pretrained`` (e.g.
            ``{{"cuda:0": "28GiB", "cpu": "60GiB"}}``). ``None`` lets
            HF decide.
        trust_remote_code: Passed through to both ``AutoTokenizer`` and
            ``AutoModelForCausalLM``. Defaults to ``False``.

    Returns:
        A :class:`LoadedModel` with ``model``, ``tokenizer``,
        ``device``, and ``model_path`` fields.

    Example::

        from delta_lab.model_io import load_model

        lm = load_model("meta-llama/Llama-3.1-8B-Instruct",
                         device="cuda:0")
        out = lm.model.generate(
            **lm.tokenizer("Hello", return_tensors="pt").to(
                lm.model.device),
            max_new_tokens=32,
        )
        print(lm.tokenizer.decode(out[0], skip_special_tokens=True))
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Ensure HF tokens are in the environment for gated downloads.
    resolved_token = _resolve_hf_token()
    if resolved_token:
        os.environ.setdefault("HF_TOKEN", resolved_token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", resolved_token)

    # Aggressively clear CUDA cache before loading. Without this,
    # device_map="auto" sees PyTorch's cached pages from a previously-
    # unloaded model and may decide to CPU-offload the new model even
    # when the GPU has plenty of physical RAM free.
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {
        "device_map": device,
        "torch_dtype": dtype,
        "trust_remote_code": trust_remote_code,
    }
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.train(False)

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=device,
        model_path=model_path,
    )


def load_tokenizer(
    model_path: str,
    *,
    trust_remote_code: bool = False,
) -> Any:
    """Load only a tokenizer (no model weights).

    Useful for scoring, prompt formatting, or token-id resolution
    without the memory cost of loading full model weights. Several
    scripts in the project need only the tokenizer for logprob-MCQ
    scoring or chat-template application.

    Args:
        model_path: HuggingFace repo id or local path.
        trust_remote_code: Passed to ``AutoTokenizer.from_pretrained``.

    Returns:
        An ``AutoTokenizer`` instance with ``pad_token`` set to
        ``eos_token`` when absent.

    Example::

        from delta_lab.model_io import load_tokenizer

        tok = load_tokenizer("meta-llama/Llama-3.1-8B-Instruct")
        ids = tok("Hello world", return_tensors="pt")
    """
    from transformers import AutoTokenizer

    # Ensure HF tokens are in the environment for gated repos.
    resolved_token = _resolve_hf_token()
    if resolved_token:
        os.environ.setdefault("HF_TOKEN", resolved_token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", resolved_token)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_delta_tensors(
    base_dir: Path,
    donor_dir: Path,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Compute per-tensor deltas (donor - base) for all shared tensors.

    Only tensors present in BOTH models are included. Shape mismatches on
    vocab-sized tensors (embed_tokens, lm_head) are handled by truncating
    to the smaller dimension.

    Args:
        base_dir: Path to the base model directory.
        donor_dir: Path to the donor model directory.
        dtype: Computation dtype (default: float32).

    Returns:
        Dict mapping tensor names to delta tensors.
    """
    base_map = load_weight_map(base_dir)
    donor_map = load_weight_map(donor_dir)

    shared_names = set(base_map.keys()) & set(donor_map.keys())
    deltas: Dict[str, torch.Tensor] = {}

    with SafetensorsReader(base_dir) as base_reader, \
         SafetensorsReader(donor_dir) as donor_reader:
        for name in sorted(shared_names):
            bt = base_reader.get_tensor(name).to(dtype)
            dt = donor_reader.get_tensor(name).to(dtype)
            if bt.shape != dt.shape:
                if _is_vocab_tensor(name) and dt.shape[0] != bt.shape[0]:
                    min_rows = min(dt.shape[0], bt.shape[0])
                    bt = bt[:min_rows]
                    dt = dt[:min_rows]
                    logger.info(
                        "Vocab mismatch on %s: truncated to %d rows", name, min_rows
                    )
                else:
                    logger.warning(
                        "Shape mismatch on %s: base=%s donor=%s, skipping",
                        name, bt.shape, dt.shape,
                    )
                    continue
            deltas[name] = dt - bt

    logger.info("Computed %d delta tensors", len(deltas))
    return deltas


def stream_interpolate(
    base_dir: Path,
    donor_dir: Path,
    lam: float,
    output_dir: Path,
    output_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Stream-interpolate: merged_t = (1-lam)*base + lam*donor, shard by shard.

    This is the BMC-Lite materialization pattern extracted for reuse.
    Produces a full model checkpoint at *output_dir* with config/tokenizer
    files copied from base.

    Args:
        base_dir: Path to base model.
        donor_dir: Path to donor model.
        lam: Interpolation weight in [0, 1]. lam=0 is pure base; lam=1 is
            pure donor.
        output_dir: Where to write the merged checkpoint.
        output_dtype: Storage dtype for merged tensors.

    Returns:
        *output_dir* (for chaining).
    """
    base_dir, donor_dir, output_dir = Path(base_dir), Path(donor_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_map = load_weight_map(base_dir)
    donor_map = load_weight_map(donor_dir)

    # Group base tensors by shard.
    shards: Dict[str, list] = {}
    for tn, sf in sorted(base_map.items()):
        shards.setdefault(sf, []).append(tn)

    new_weight_map: Dict[str, str] = {}

    for sf, tensors in shards.items():
        merged: Dict[str, torch.Tensor] = {}
        with safe_open(str(base_dir / sf), framework="pt") as bf:
            for tn in tensors:
                bt = bf.get_tensor(tn).float()
                donor_sf = donor_map.get(tn)
                if donor_sf is None:
                    merged[tn] = bt.to(output_dtype)
                    continue
                with safe_open(str(donor_dir / donor_sf), framework="pt") as df:
                    dt = df.get_tensor(tn).float()
                if dt.shape != bt.shape:
                    if _is_vocab_tensor(tn) and dt.shape[0] > bt.shape[0]:
                        dt = dt[: bt.shape[0], :]
                    else:
                        logger.warning(
                            "Shape mismatch on %s (%s vs %s), keeping base",
                            tn, bt.shape, dt.shape,
                        )
                        merged[tn] = bt.to(output_dtype)
                        continue
                with torch.no_grad():
                    merged[tn] = ((1 - lam) * bt + lam * dt).to(output_dtype)

        save_file(merged, str(output_dir / sf))
        for tn in tensors:
            new_weight_map[tn] = sf
        del merged
        gc.collect()

    # Write index.
    total_size = sum(
        (output_dir / s).stat().st_size for s in set(new_weight_map.values())
    )
    index = {"metadata": {"total_size": total_size}, "weight_map": new_weight_map}
    with open(output_dir / "model.safetensors.index.json", "w") as f:
        json.dump(index, f, indent=2)

    # Copy config/tokenizer files.
    for fn in _COPY_FILES:
        src = base_dir / fn
        if src.exists():
            shutil.copy2(src, output_dir / fn)

    logger.info("Interpolated checkpoint written to %s", output_dir)
    return output_dir


def _is_vocab_tensor(name: str) -> bool:
    """Return True for embedding/lm_head tensors that may have vocab-size mismatches.

    Donors like Tulu extend the base vocab (128256 -> 128264), so these
    tensors need row-truncation rather than skipping on shape mismatch.
    """
    return "embed_tokens.weight" in name or "lm_head.weight" in name


def iter_shard_tensors(
    model_dir: Path,
    tensor_names: Optional[list] = None,
    dtype: torch.dtype = torch.float32,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Iterate over tensors in a model, yielding (name, tensor) pairs.

    Args:
        model_dir: Path to the model directory.
        tensor_names: Optional subset of tensor names to load. If None,
            yields all tensors.
        dtype: Dtype to cast tensors to.

    Yields:
        (tensor_name, tensor) pairs.
    """
    with SafetensorsReader(model_dir) as reader:
        names = tensor_names if tensor_names else list(reader.tensor_names())
        for name in names:
            yield name, reader.get_tensor(name).to(dtype)
