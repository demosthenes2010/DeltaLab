"""Model compatibility verifier for the Retention-Safe Delta Lab.

This module is the FIRST gate in the pipeline. It determines whether a donor
model checkpoint is compatible with a base model for delta merging. Nothing
proceeds without a PASS or WARN verdict.

Checks performed:
  1. Architecture-critical config.json fields
  2. Tokenizer identity (vocab hash, special tokens, added tokens)
  3. Prompting metadata (chat_template, generation_config)
  4. Safetensors tensor name and shape enumeration
  5. Lineage sanity tripwires (global/embed/lm_head relative deltas)
  6. Quantized-only and LoRA adapter detection

Streaming design: tensors are loaded one at a time via safetensors.safe_open
on CPU. Norm accumulation uses float64 to avoid precision loss.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from safetensors import safe_open

from .safety import check_model_safety
from .schemas import (
    CompatibilityReport,
    CompatibilityVerdict,
    HashRecord,
    ModelRef,
    sha256_bytes,
    sha256_file,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Architecture-critical config fields
# ---------------------------------------------------------------------------

_ARCH_CRITICAL_FIELDS: List[str] = [
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
]

_VOCAB_FIELDS: List[str] = [
    "vocab_size",
]

_ROPE_FIELDS: List[str] = [
    "rope_theta",
    "rope_scaling",
    "max_position_embeddings",
]

# ---------------------------------------------------------------------------
# Lineage tripwire thresholds (Section 6.2.1)
# ---------------------------------------------------------------------------

_GLOBAL_REL_DELTA_WARN: float = 0.02
_GLOBAL_REL_DELTA_QUARANTINE: float = 0.10
_EMBED_LM_HEAD_REL_DELTA_QUARANTINE: float = 0.02
_CHANGED_FRACTION_WARN: float = 0.95

# Tensors with relative delta below this are considered unchanged.
# This avoids counting floating-point noise as a real change.
_TINY_RELATIVE_THRESHOLD: float = 1e-6

_EPS: float = 1e-12

# Tokenizer config keys that are vocabulary-identity-bearing and should NOT
# be included in the prompting-metadata hash.
_TOKENIZER_IDENTITY_KEYS: Set[str] = {
    "vocab_size",
    "model_max_length",
    "added_tokens_decoder",
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "sep_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
}

# Fields that signal a quantized-only checkpoint in config.json.
_QUANT_CONFIG_KEY: str = "quantization_config"
_QUANT_METHODS: Set[str] = {"bitsandbytes", "gptq", "awq", "bnb", "squeezellm", "eetq"}
_QUANT_FILE_SUFFIXES: Set[str] = {".gguf", ".gptq"}


# =========================================================================
# Public API
# =========================================================================

def verify_compatibility(
    base: ModelRef,
    donor: ModelRef,
    *,
    allow_tokenizer_mismatch: bool = False,
    thresholds: Optional[Dict[str, float]] = None,
) -> CompatibilityReport:
    """Run the full compatibility gate between *base* and *donor*.

    This function never raises on expected incompatibilities; instead it
    returns a structured :class:`CompatibilityReport` with the appropriate
    verdict and reasons. Unexpected I/O errors are raised.

    Parameters
    ----------
    base:
        Reference to the base model directory (must contain config.json and
        safetensors files).
    donor:
        Reference to the donor model directory.
    allow_tokenizer_mismatch:
        If True, a tokenizer identity mismatch produces QUARANTINE instead
        of REJECT.
    thresholds:
        Optional dict to override module-level lineage tripwire constants.
        Supported keys (defaults match module constants):
          - global_relative_delta_warn (default: 0.02)
          - global_relative_delta_quarantine (default: 0.10)
          - embed_lm_head_quarantine (default: 0.02)
          - changed_fraction_warn (default: 0.95)

    Returns
    -------
    CompatibilityReport
    """
    _th = thresholds or {}
    _global_warn = _th.get("global_relative_delta_warn", _GLOBAL_REL_DELTA_WARN)
    _global_quarantine = _th.get("global_relative_delta_quarantine", _GLOBAL_REL_DELTA_QUARANTINE)
    _embed_lm_quarantine = _th.get("embed_lm_head_quarantine", _EMBED_LM_HEAD_REL_DELTA_QUARANTINE)
    _changed_warn = _th.get("changed_fraction_warn", _CHANGED_FRACTION_WARN)
    warnings: List[str] = []
    quarantine_reasons: List[str] = []
    reject_reasons: List[str] = []
    hashes = HashRecord()

    base_path = Path(base.path)
    donor_path = Path(donor.path)

    # ------------------------------------------------------------------
    # 0a. Safety checks (unsafe formats, code files, auto_map)
    # ------------------------------------------------------------------
    if base_path.is_dir():
        safe_b, safety_warnings_b = check_model_safety(str(base_path))
        if not safe_b:
            warnings.extend(safety_warnings_b)
    if donor_path.is_dir():
        safe_d, safety_warnings_d = check_model_safety(str(donor_path))
        if not safe_d:
            warnings.extend(safety_warnings_d)

    # ------------------------------------------------------------------
    # 0. Existence checks
    # ------------------------------------------------------------------
    if not base_path.is_dir():
        reject_reasons.append(f"base path does not exist: {base.path}")
    if not donor_path.is_dir():
        reject_reasons.append(f"donor path does not exist: {donor.path}")
    if reject_reasons:
        return _build_report(
            base, donor, warnings, quarantine_reasons, reject_reasons, hashes,
        )

    # ------------------------------------------------------------------
    # 1. LoRA adapter detection  (reject early -- bare adapters cannot
    #    participate in the same-shape delta pipeline)
    # ------------------------------------------------------------------
    donor_is_lora = _detect_lora(donor_path)
    if donor_is_lora:
        reject_reasons.append(
            "donor is a LoRA adapter (adapter_config.json detected); "
            "merge into base first before running the delta pipeline"
        )

    base_is_lora = _detect_lora(base_path)
    if base_is_lora:
        reject_reasons.append(
            "base is a LoRA adapter (adapter_config.json detected); "
            "a full-weight base checkpoint is required"
        )

    if reject_reasons:
        return _build_report(
            base, donor, warnings, quarantine_reasons, reject_reasons, hashes,
        )

    # ------------------------------------------------------------------
    # 2. Config comparison
    # ------------------------------------------------------------------
    base_cfg = _load_json(base_path / "config.json")
    donor_cfg = _load_json(donor_path / "config.json")

    if base_cfg is None:
        reject_reasons.append("base config.json missing or unreadable")
    if donor_cfg is None:
        reject_reasons.append("donor config.json missing or unreadable")
    if reject_reasons:
        return _build_report(
            base, donor, warnings, quarantine_reasons, reject_reasons, hashes,
        )

    assert base_cfg is not None and donor_cfg is not None  # for type checker

    hashes.base_config_sha256 = sha256_bytes(
        json.dumps(base_cfg, sort_keys=True).encode()
    )
    hashes.donor_config_sha256 = sha256_bytes(
        json.dumps(donor_cfg, sort_keys=True).encode()
    )

    config_ok, config_issues = _compare_configs(base_cfg, donor_cfg)

    # Separate hard rejects from warnings coming out of config comparison.
    for issue in config_issues:
        if issue.startswith("[REJECT]"):
            reject_reasons.append(issue.removeprefix("[REJECT] "))
        elif issue.startswith("[QUARANTINE]"):
            quarantine_reasons.append(issue.removeprefix("[QUARANTINE] "))
        else:
            warnings.append(issue)

    # Quantized-only detection
    if _is_quantized_only(donor_cfg, donor_path):
        reject_reasons.append(
            "donor appears to be a quantized-only checkpoint "
            "(quantization_config detected or quantized file formats present)"
        )
    if _is_quantized_only(base_cfg, base_path):
        reject_reasons.append(
            "base appears to be a quantized-only checkpoint"
        )

    # Derive family string from config
    family = _derive_family(base_cfg)

    # ------------------------------------------------------------------
    # 3. Tokenizer identity
    # ------------------------------------------------------------------
    tok_id_match, base_tok_hash, donor_tok_hash = _compare_tokenizer_identity(
        base.path, donor.path,
    )
    hashes.base_tokenizer_identity_sha256 = base_tok_hash
    hashes.donor_tokenizer_identity_sha256 = donor_tok_hash

    if not tok_id_match:
        if allow_tokenizer_mismatch:
            quarantine_reasons.append("tokenizer identity mismatch (allowed by flag)")
        else:
            reject_reasons.append("tokenizer identity mismatch")

    # ------------------------------------------------------------------
    # 4. Prompting metadata
    # ------------------------------------------------------------------
    pm_match, base_pm_hash, donor_pm_hash = _compare_prompting_metadata(
        base.path, donor.path,
    )
    hashes.base_prompting_metadata_sha256 = base_pm_hash
    hashes.donor_prompting_metadata_sha256 = donor_pm_hash

    dual_template = False
    if not pm_match:
        warnings.append("prompting metadata differs (chat_template / generation_config)")
        dual_template = True

    # ------------------------------------------------------------------
    # 5. Tensor enumeration and shape comparison
    # ------------------------------------------------------------------
    base_tensors = _enumerate_tensors(base.path)
    donor_tensors = _enumerate_tensors(donor.path)

    if base_tensors is None:
        reject_reasons.append("no safetensors files found for base model")
    if donor_tensors is None:
        reject_reasons.append("no safetensors files found for donor model")

    tensor_name_match = True
    tensor_shape_match = True

    if base_tensors is not None and donor_tensors is not None:
        base_names = set(base_tensors.keys())
        donor_names = set(donor_tensors.keys())

        only_in_base = base_names - donor_names
        only_in_donor = donor_names - base_names

        if only_in_base:
            tensor_name_match = False
            reject_reasons.append(
                f"tensors in base but missing from donor ({len(only_in_base)}): "
                + ", ".join(sorted(only_in_base)[:5])
                + ("..." if len(only_in_base) > 5 else "")
            )
        if only_in_donor:
            tensor_name_match = False
            reject_reasons.append(
                f"tensors in donor but missing from base ({len(only_in_donor)}): "
                + ", ".join(sorted(only_in_donor)[:5])
                + ("..." if len(only_in_donor) > 5 else "")
            )

        # Shape comparison on shared names
        common_names = sorted(base_names & donor_names)
        shape_mismatches: List[str] = []
        for name in common_names:
            if base_tensors[name] != donor_tensors[name]:
                tensor_shape_match = False
                shape_mismatches.append(
                    f"{name}: base={base_tensors[name]} vs donor={donor_tensors[name]}"
                )
        if shape_mismatches:
            embed_only = all(
                "embed_tokens" in m or "lm_head" in m
                for m in shape_mismatches
            )
            msg = (
                f"tensor shape mismatches ({len(shape_mismatches)}): "
                + "; ".join(shape_mismatches[:5])
                + ("..." if len(shape_mismatches) > 5 else "")
            )
            if embed_only and allow_tokenizer_mismatch:
                quarantine_reasons.append(
                    f"embed/lm_head shape mismatch (vocab extended), mergeable with skip"
                )
                warnings.append(msg)
            else:
                reject_reasons.append(msg)
    else:
        tensor_name_match = False
        tensor_shape_match = False
        common_names = []

    # ------------------------------------------------------------------
    # 6. Lineage sanity tripwires (only if no reject yet on tensors)
    # ------------------------------------------------------------------
    lineage_sanity: Dict[str, float] = {}

    # Only compute lineage tripwires if we have matching tensors to compare
    # and no tensor-level rejects already.
    shape_compatible_names = [
        n for n in common_names
        if base_tensors is not None and donor_tensors is not None
        and base_tensors.get(n) == donor_tensors.get(n)
    ] if base_tensors and donor_tensors else []

    can_compute_lineage = (
        base_tensors is not None
        and donor_tensors is not None
        and tensor_name_match
        and len(shape_compatible_names) > 0
    )

    if can_compute_lineage:
        assert base_tensors is not None and donor_tensors is not None
        lineage_sanity = _compute_lineage_tripwires(
            base.path, donor.path, sorted(shape_compatible_names),
        )

        grd = lineage_sanity.get("global_relative_delta", 0.0)
        erd = lineage_sanity.get("embedding_relative_delta", 0.0)
        lrd = lineage_sanity.get("lm_head_relative_delta", 0.0)
        cf = lineage_sanity.get("changed_tensor_fraction", 0.0)

        if grd > _global_quarantine:
            quarantine_reasons.append(
                f"global_relative_delta={grd:.4f} exceeds quarantine "
                f"threshold {_global_quarantine}"
            )
        elif grd > _global_warn:
            warnings.append(
                f"global_relative_delta={grd:.4f} exceeds warn "
                f"threshold {_global_warn}"
            )

        if erd > _embed_lm_quarantine:
            quarantine_reasons.append(
                f"embedding_relative_delta={erd:.4f} exceeds quarantine "
                f"threshold {_embed_lm_quarantine}"
            )

        if lrd > _embed_lm_quarantine:
            quarantine_reasons.append(
                f"lm_head_relative_delta={lrd:.4f} exceeds quarantine "
                f"threshold {_embed_lm_quarantine}"
            )

        if cf > _changed_warn:
            warnings.append(
                f"changed_tensor_fraction={cf:.4f} exceeds warn "
                f"threshold {_changed_warn}"
            )

    # ------------------------------------------------------------------
    # 7. Build final report
    # ------------------------------------------------------------------
    return _build_report(
        base,
        donor,
        warnings,
        quarantine_reasons,
        reject_reasons,
        hashes,
        family=family,
        config_match=config_ok,
        tokenizer_identity_match=tok_id_match,
        prompting_metadata_match=pm_match,
        dual_template_eval_required=dual_template,
        tensor_name_match=tensor_name_match,
        tensor_shape_match=tensor_shape_match,
        lineage_sanity=lineage_sanity,
    )


# =========================================================================
# Internal: config comparison
# =========================================================================

def _compare_configs(
    base_cfg: Dict[str, Any],
    donor_cfg: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """Compare architecture-critical config fields.

    Returns (all_critical_match, list_of_issue_strings).
    Issue strings are prefixed with [REJECT], [QUARANTINE], or bare (=warning).
    """
    issues: List[str] = []
    all_match = True

    # Hard-reject fields: any mismatch in these means the models are
    # architecturally incompatible.
    for field in _ARCH_CRITICAL_FIELDS:
        base_val = base_cfg.get(field)
        donor_val = donor_cfg.get(field)
        if base_val != donor_val:
            all_match = False
            issues.append(
                f"[REJECT] {field} mismatch: base={base_val!r} vs donor={donor_val!r}"
            )

    # RoPE parameters: mismatch is quarantine-worthy (context length may
    # differ but the model could still be usable with care).
    for field in _ROPE_FIELDS:
        base_val = base_cfg.get(field)
        donor_val = donor_cfg.get(field)
        if base_val != donor_val:
            issues.append(
                f"[QUARANTINE] {field} mismatch: base={base_val!r} vs donor={donor_val!r}"
            )

    for field in _VOCAB_FIELDS:
        base_val = base_cfg.get(field)
        donor_val = donor_cfg.get(field)
        if base_val != donor_val:
            issues.append(
                f"[QUARANTINE] {field} mismatch: base={base_val!r} vs donor={donor_val!r}"
            )

    # Soft fields: warn but do not reject.
    base_tied = base_cfg.get("tie_word_embeddings")
    donor_tied = donor_cfg.get("tie_word_embeddings")
    if base_tied != donor_tied:
        issues.append(
            f"tie_word_embeddings mismatch: base={base_tied!r} vs donor={donor_tied!r}"
        )

    base_dtype = base_cfg.get("torch_dtype")
    donor_dtype = donor_cfg.get("torch_dtype")
    if base_dtype != donor_dtype:
        # Only warn if both are loadable as FP16/BF16
        loadable = {"float16", "bfloat16", "float32"}
        if base_dtype in loadable and donor_dtype in loadable:
            issues.append(
                f"torch_dtype differs: base={base_dtype!r} vs donor={donor_dtype!r} "
                "(both loadable, not a hard failure)"
            )
        else:
            issues.append(
                f"[QUARANTINE] torch_dtype mismatch with non-standard type: "
                f"base={base_dtype!r} vs donor={donor_dtype!r}"
            )

    return all_match, issues


# =========================================================================
# Internal: tokenizer identity
# =========================================================================

def _compare_tokenizer_identity(
    base_path: str,
    donor_path: str,
) -> Tuple[bool, str, str]:
    """Compare tokenizer vocabulary identity.

    Builds a canonical representation from the tokenizer's vocabulary, added
    tokens, and special token mappings, then hashes it. This avoids false
    mismatches from whitespace or key-ordering differences in raw files.

    Returns (match, base_hash, donor_hash).
    """
    base_canon = _build_tokenizer_identity_canon(base_path)
    donor_canon = _build_tokenizer_identity_canon(donor_path)

    if base_canon is None or donor_canon is None:
        # If we cannot build a canonical form for either tokenizer, treat
        # them as mismatched. The hashes will be empty strings.
        return False, "", ""

    base_hash = sha256_bytes(base_canon)
    donor_hash = sha256_bytes(donor_canon)
    return base_hash == donor_hash, base_hash, donor_hash


def _build_tokenizer_identity_canon(model_path: str) -> Optional[bytes]:
    """Build a canonical byte representation of tokenizer identity.

    Uses transformers.AutoTokenizer to load the tokenizer, then extracts:
      - Full vocabulary (sorted)
      - Added tokens (sorted by string representation)
      - Special token strings and IDs (sorted)
      - vocab_size

    Returns canonical JSON bytes, or None if the tokenizer cannot be loaded.
    """
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=False,
            use_fast=True,
        )
    except Exception as exc:
        logger.warning("Failed to load tokenizer from %s: %s", model_path, exc)
        # Fall back to file-based hashing
        return _build_tokenizer_identity_from_files(model_path)

    vocab = sorted(tok.get_vocab().items(), key=lambda kv: (kv[1], kv[0]))

    # Added tokens: extract from added_tokens_decoder if available
    added_tokens: List[str] = []
    if hasattr(tok, "added_tokens_decoder") and tok.added_tokens_decoder:
        added_tokens = sorted(str(t) for t in tok.added_tokens_decoder.values())

    # Special tokens map
    special_map: Dict[str, Any] = {}
    if hasattr(tok, "special_tokens_map") and tok.special_tokens_map:
        for key, val in sorted(tok.special_tokens_map.items()):
            if isinstance(val, list):
                special_map[key] = sorted(str(v) for v in val)
            else:
                special_map[key] = str(val)

    # Special token IDs
    special_ids: Dict[str, Optional[int]] = {}
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        special_ids[attr] = getattr(tok, attr, None)

    canon_dict = {
        "vocab": vocab,
        "added_tokens": added_tokens,
        "special_tokens_map": special_map,
        "special_token_ids": special_ids,
        "vocab_size": tok.vocab_size,
    }

    return json.dumps(canon_dict, sort_keys=True, ensure_ascii=True).encode("utf-8")


def _build_tokenizer_identity_from_files(model_path: str) -> Optional[bytes]:
    """Fallback: build tokenizer identity by hashing raw tokenizer files.

    Used when AutoTokenizer.from_pretrained fails (e.g. missing dependencies).
    Hashes tokenizer.json or tokenizer.model if present, plus special_tokens_map.json.
    """
    p = Path(model_path)
    parts: List[bytes] = []

    for fname in ("tokenizer.json", "tokenizer.model", "special_tokens_map.json"):
        fpath = p / fname
        if fpath.is_file():
            parts.append(f"FILE:{fname}:".encode())
            parts.append(sha256_file(fpath).encode())

    if not parts:
        return None

    return b"|".join(parts)


# =========================================================================
# Internal: prompting metadata
# =========================================================================

def _compare_prompting_metadata(
    base_path: str,
    donor_path: str,
) -> Tuple[bool, str, str]:
    """Compare chat template and generation config.

    Returns (match, base_hash, donor_hash).
    """
    base_canon = _build_prompting_metadata_canon(base_path)
    donor_canon = _build_prompting_metadata_canon(donor_path)

    base_hash = sha256_bytes(base_canon) if base_canon else ""
    donor_hash = sha256_bytes(donor_canon) if donor_canon else ""

    if not base_canon and not donor_canon:
        # Neither has prompting metadata -- treat as match.
        return True, "", ""

    if not base_canon or not donor_canon:
        # One has it, the other doesn't -- mismatch.
        return False, base_hash, donor_hash

    return base_hash == donor_hash, base_hash, donor_hash


def _build_prompting_metadata_canon(model_path: str) -> Optional[bytes]:
    """Build canonical bytes from prompting metadata files.

    Extracts:
      - chat_template from tokenizer_config.json (non-vocab fields)
      - generation_config.json contents
    """
    p = Path(model_path)
    parts: Dict[str, Any] = {}

    # tokenizer_config.json: extract only non-identity fields
    tc_path = p / "tokenizer_config.json"
    if tc_path.is_file():
        tc = _load_json(tc_path)
        if tc is not None:
            non_identity = {
                k: v for k, v in tc.items()
                if k not in _TOKENIZER_IDENTITY_KEYS
            }
            parts["tokenizer_config_metadata"] = non_identity

    # generation_config.json
    gc_path = p / "generation_config.json"
    if gc_path.is_file():
        gc = _load_json(gc_path)
        if gc is not None:
            parts["generation_config"] = gc

    if not parts:
        return None

    return json.dumps(parts, sort_keys=True, ensure_ascii=True).encode("utf-8")


# =========================================================================
# Internal: tensor enumeration
# =========================================================================

def _enumerate_tensors(model_path: str) -> Optional[Dict[str, List[int]]]:
    """Return {tensor_name: shape_as_list} for all tensors in a checkpoint.

    Handles three layouts:
      1. Sharded: model.safetensors.index.json present -- parse weight_map.
      2. Single: model.safetensors present.
      3. None found: return None.

    Shapes are read from safetensors metadata without loading tensor data.
    """
    p = Path(model_path)
    index_path = p / "model.safetensors.index.json"
    single_path = p / "model.safetensors"

    if index_path.is_file():
        return _enumerate_tensors_sharded(p, index_path)
    elif single_path.is_file():
        return _enumerate_tensors_single(single_path)
    else:
        # Check for any .safetensors files (non-standard naming)
        st_files = sorted(p.glob("*.safetensors"))
        if st_files:
            # Use the first one (adapter_model.safetensors, etc.)
            return _enumerate_tensors_single(st_files[0])
        return None


def _enumerate_tensors_sharded(
    model_dir: Path,
    index_path: Path,
) -> Optional[Dict[str, List[int]]]:
    """Enumerate tensors from a sharded safetensors checkpoint.

    The index file contains a weight_map: {tensor_name: shard_filename}.
    We open each unique shard file and read its tensor metadata.
    """
    index_data = _load_json(index_path)
    if index_data is None:
        return None

    weight_map: Dict[str, str] = index_data.get("weight_map", {})
    if not weight_map:
        return None

    # Unique shard files
    shard_files: Set[str] = set(weight_map.values())
    result: Dict[str, List[int]] = {}

    for shard_name in sorted(shard_files):
        shard_path = model_dir / shard_name
        if not shard_path.is_file():
            logger.warning("Shard file missing: %s", shard_path)
            continue
        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for name in f.keys():
                    result[name] = list(f.get_slice(name).get_shape())
        except Exception as exc:
            logger.warning("Error reading shard %s: %s", shard_path, exc)
            continue

    return result if result else None


def _enumerate_tensors_single(
    safetensors_path: Path,
) -> Optional[Dict[str, List[int]]]:
    """Enumerate tensors from a single safetensors file."""
    try:
        result: Dict[str, List[int]] = {}
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for name in f.keys():
                result[name] = list(f.get_slice(name).get_shape())
        return result if result else None
    except Exception as exc:
        logger.warning("Error reading %s: %s", safetensors_path, exc)
        return None


# =========================================================================
# Internal: lineage sanity tripwires (Section 6.2.1)
# =========================================================================

def _compute_lineage_tripwires(
    base_path: str,
    donor_path: str,
    tensor_names: List[str],
) -> Dict[str, float]:
    """Compute lineage sanity metrics by streaming tensors one at a time.

    Only call this on the intersection of tensor names with matching shapes.
    Accumulates squared Frobenius norms in float64 for numerical stability.

    Returns a dict with keys:
      - global_relative_delta
      - embedding_relative_delta
      - lm_head_relative_delta
      - changed_tensor_fraction
    """
    base_loader = _StreamingTensorLoader(base_path)
    donor_loader = _StreamingTensorLoader(donor_path)

    # Accumulators in float64
    global_delta_sq: float = 0.0
    global_base_sq: float = 0.0
    embed_delta_sq: float = 0.0
    embed_base_sq: float = 0.0
    lm_head_delta_sq: float = 0.0
    lm_head_base_sq: float = 0.0

    changed_count: int = 0
    total_count: int = len(tensor_names)
    embed_found: bool = False
    lm_head_found: bool = False

    for name in tensor_names:
        try:
            base_t = base_loader.load(name)
            donor_t = donor_loader.load(name)
        except Exception as exc:
            logger.warning("Failed to load tensor %s: %s", name, exc)
            continue

        # Compute in float32 at minimum for accuracy
        base_f = base_t.float()
        donor_f = donor_t.float()
        delta_f = donor_f - base_f

        # Squared Frobenius norms, accumulated as Python float (float64)
        d_sq = float(torch.sum(delta_f * delta_f).item())
        b_sq = float(torch.sum(base_f * base_f).item())

        global_delta_sq += d_sq
        global_base_sq += b_sq

        # Per-tensor relative delta for changed_tensor_fraction
        rel_delta = math.sqrt(d_sq) / (math.sqrt(b_sq) + _EPS)
        if rel_delta > _TINY_RELATIVE_THRESHOLD:
            changed_count += 1

        # Track embedding and lm_head specifically
        if _is_embedding_tensor(name):
            embed_delta_sq += d_sq
            embed_base_sq += b_sq
            embed_found = True
        elif _is_lm_head_tensor(name):
            lm_head_delta_sq += d_sq
            lm_head_base_sq += b_sq
            lm_head_found = True

        # Eagerly free tensors to keep memory flat
        del base_t, donor_t, base_f, donor_f, delta_f

    result: Dict[str, float] = {}

    result["global_relative_delta"] = (
        math.sqrt(global_delta_sq) / (math.sqrt(global_base_sq) + _EPS)
    )

    if embed_found:
        result["embedding_relative_delta"] = (
            math.sqrt(embed_delta_sq) / (math.sqrt(embed_base_sq) + _EPS)
        )
    else:
        result["embedding_relative_delta"] = 0.0

    # lm_head: when tie_word_embeddings is True, lm_head.weight may be absent.
    # Fall back to embed_tokens delta in that case.
    if lm_head_found:
        result["lm_head_relative_delta"] = (
            math.sqrt(lm_head_delta_sq) / (math.sqrt(lm_head_base_sq) + _EPS)
        )
    elif embed_found:
        # Tied embeddings: lm_head mirrors embed_tokens
        result["lm_head_relative_delta"] = result["embedding_relative_delta"]
    else:
        result["lm_head_relative_delta"] = 0.0

    result["changed_tensor_fraction"] = (
        changed_count / total_count if total_count > 0 else 0.0
    )

    return result


# =========================================================================
# Internal: streaming tensor loader
# =========================================================================

class _StreamingTensorLoader:
    """Loads tensors one at a time from safetensors files (single or sharded).

    Caches file handles for the duration of the computation to avoid
    re-opening shard files on every tensor access.
    """

    def __init__(self, model_path: str) -> None:
        self._model_dir = Path(model_path)
        self._weight_map: Optional[Dict[str, str]] = None
        self._handles: Dict[str, Any] = {}
        self._single_path: Optional[Path] = None

        index_path = self._model_dir / "model.safetensors.index.json"
        single_path = self._model_dir / "model.safetensors"

        if index_path.is_file():
            index_data = _load_json(index_path)
            if index_data is not None:
                self._weight_map = index_data.get("weight_map", {})
        elif single_path.is_file():
            self._single_path = single_path
        else:
            # Try any .safetensors file
            st_files = sorted(self._model_dir.glob("*.safetensors"))
            if st_files:
                self._single_path = st_files[0]

    def load(self, tensor_name: str) -> torch.Tensor:
        """Load a single tensor by name. Returns a CPU tensor."""
        if self._weight_map is not None:
            shard_name = self._weight_map.get(tensor_name)
            if shard_name is None:
                raise KeyError(
                    f"Tensor {tensor_name!r} not in weight_map for {self._model_dir}"
                )
            shard_path = self._model_dir / shard_name
            handle = self._get_handle(str(shard_path))
        elif self._single_path is not None:
            handle = self._get_handle(str(self._single_path))
        else:
            raise FileNotFoundError(
                f"No safetensors files found in {self._model_dir}"
            )

        return handle.get_tensor(tensor_name)

    def _get_handle(self, path: str) -> Any:
        """Get or create a cached safe_open handle."""
        if path not in self._handles:
            self._handles[path] = safe_open(path, framework="pt", device="cpu")
        return self._handles[path]

    def close(self) -> None:
        """Close all cached file handles."""
        self._handles.clear()

    def __del__(self) -> None:
        self.close()


# =========================================================================
# Internal: detection helpers
# =========================================================================

def _detect_lora(model_dir: Path) -> bool:
    """Check whether *model_dir* contains a LoRA adapter."""
    adapter_config = model_dir / "adapter_config.json"
    adapter_model = model_dir / "adapter_model.safetensors"
    adapter_bin = model_dir / "adapter_model.bin"
    return adapter_config.is_file() or adapter_model.is_file() or adapter_bin.is_file()


def _is_quantized_only(cfg: Dict[str, Any], model_dir: Path) -> bool:
    """Detect whether a checkpoint is quantized-only.

    Checks:
      1. quantization_config key in config.json.
      2. Presence of .gguf or .gptq files in the directory.
    """
    # Config-based detection
    quant_cfg = cfg.get(_QUANT_CONFIG_KEY)
    if quant_cfg is not None:
        quant_method = ""
        if isinstance(quant_cfg, dict):
            quant_method = str(quant_cfg.get("quant_method", "")).lower()
        if quant_method in _QUANT_METHODS:
            return True

    # File-based detection
    for suffix in _QUANT_FILE_SUFFIXES:
        if list(model_dir.glob(f"*{suffix}")):
            return True

    return False


def _is_embedding_tensor(name: str) -> bool:
    """Check if a tensor name corresponds to the embedding layer."""
    return name in (
        "model.embed_tokens.weight",
        "transformer.wte.weight",
        "gpt_neox.embed_in.weight",
    ) or name.endswith("embed_tokens.weight")


def _is_lm_head_tensor(name: str) -> bool:
    """Check if a tensor name corresponds to the LM head."""
    return name in (
        "lm_head.weight",
        "transformer.lm_head.weight",
    ) or name.endswith("lm_head.weight")


def _derive_family(cfg: Dict[str, Any]) -> str:
    """Derive a family string from config fields."""
    model_type = cfg.get("model_type", "unknown")
    hidden_size = cfg.get("hidden_size", 0)
    num_layers = cfg.get("num_hidden_layers", 0)
    return f"{model_type}_{hidden_size}_{num_layers}l"


# =========================================================================
# Internal: verdict construction
# =========================================================================

def _build_report(
    base: ModelRef,
    donor: ModelRef,
    warnings: List[str],
    quarantine_reasons: List[str],
    reject_reasons: List[str],
    hashes: HashRecord,
    *,
    family: str = "",
    config_match: bool = True,
    tokenizer_identity_match: bool = True,
    prompting_metadata_match: bool = True,
    dual_template_eval_required: bool = False,
    tensor_name_match: bool = True,
    tensor_shape_match: bool = True,
    lineage_sanity: Optional[Dict[str, float]] = None,
) -> CompatibilityReport:
    """Build a CompatibilityReport with the correct verdict precedence.

    Verdict precedence: REJECT > QUARANTINE > WARN > PASS.
    All flags are accumulated -- no early exit -- so the report lists
    every issue found.
    """
    # Determine verdict: REJECT > QUARANTINE > WARN > PASS
    if reject_reasons:
        verdict = CompatibilityVerdict.REJECT
    elif quarantine_reasons:
        verdict = CompatibilityVerdict.QUARANTINE
    elif warnings:
        verdict = CompatibilityVerdict.WARN
    else:
        verdict = CompatibilityVerdict.PASS

    # Merge all issues into architecture_warnings for full visibility
    all_warnings = list(warnings)
    if reject_reasons:
        all_warnings.extend(f"[REJECT] {r}" for r in reject_reasons)
    if quarantine_reasons:
        all_warnings.extend(f"[QUARANTINE] {r}" for r in quarantine_reasons)

    return CompatibilityReport(
        base_id=base.id,
        donor_id=donor.id,
        compatibility=verdict,
        family=family,
        config_match=config_match,
        tokenizer_identity_match=tokenizer_identity_match,
        prompting_metadata_match=prompting_metadata_match,
        dual_template_eval_required=dual_template_eval_required,
        tensor_name_match=tensor_name_match,
        tensor_shape_match=tensor_shape_match,
        architecture_warnings=all_warnings,
        quarantine_reasons=quarantine_reasons,
        hashes=hashes,
        lineage_sanity=lineage_sanity or {},
    )


# =========================================================================
# Internal: JSON loading utility
# =========================================================================

def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    """Load a JSON file, returning None on any error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        return None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning("Failed to load %s: %s", path, exc)
        return None
