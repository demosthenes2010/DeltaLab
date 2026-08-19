"""Derive policy multipliers from R_t / A_t sensitivity maps.

Replaces hand-tuned class-multiplier YAML (P0..P5) with a data-driven
multiplier vector computed from retention and acquisition gradient norms.

Derivation
----------
For each class c in SENSITIVITY_CLASSES the per-tensor sensitivities are
averaged into ``A_c_mean`` and ``R_c_mean``. Each class then receives:

    raw_c    = (A_c_mean / max_A) ** aggressiveness
               / (R_c_mean / max_R) ** safety

Higher ``aggressiveness`` weights acquisition signal more heavily; higher
``safety`` weights retention protection more heavily. Both default to 1.0.

After all classes are scored the multipliers are normalized so the maximum
multiplier is 1.0 (matches the convention of P0..P5 in
``configs/eval_retention_base.yaml`` and the budget actuator pipeline).

Output
------
``derive_policy_from_maps`` returns a ``Dict[str, float]`` keyed by class
name (the same keys ``budgets.get_tensor_budget_multiplier`` consumes), so
the output can be passed directly as ``tensor_class_multipliers`` to
``budgets.apply_tensorwise_budget`` -- no remapping required.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple


# Default class set -- mirrors sensitivity.SENSITIVITY_CLASSES.
DEFAULT_TARGET_CLASSES: Tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "attention_qkv",
    "attention_o_proj",
    "mlp",
    "norm",
)


def _per_tensor_to_class_means(
    maps: Dict[str, float],
    name_to_class: Dict[str, str],
    target_classes: Iterable[str],
) -> Dict[str, float]:
    """Mean of per-tensor values within each target class."""
    targets = set(target_classes)
    sums: Dict[str, float] = {c: 0.0 for c in targets}
    counts: Dict[str, int] = {c: 0 for c in targets}
    for name, val in maps.items():
        cls = name_to_class.get(name)
        if cls is None or cls not in targets:
            continue
        sums[cls] += float(val)
        counts[cls] += 1
    return {
        c: (sums[c] / counts[c]) if counts[c] > 0 else 0.0
        for c in targets
    }


def _class_means_from_by_class(
    by_class: Dict[str, Dict[str, float]],
    key: str,
    target_classes: Iterable[str],
) -> Dict[str, float]:
    """Pull pre-aggregated means out of a ``by_class`` dict."""
    out: Dict[str, float] = {}
    for c in target_classes:
        block = by_class.get(c)
        if block is None:
            out[c] = 0.0
        else:
            out[c] = float(block.get(key, 0.0))
    return out


def derive_policy_from_maps(
    R_map: Dict[str, float],
    A_map: Dict[str, float],
    target_classes: Optional[List[str]] = None,
    aggressiveness: float = 1.0,
    safety: float = 1.0,
    normalize: str = "max",
    name_to_class: Optional[Dict[str, str]] = None,
    by_class: Optional[Dict[str, Dict[str, float]]] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Derive class multipliers from sensitivity maps.

    Per-class multiplier:

        raw_c = (A_c / max_A) ** aggressiveness / (R_c / max_R) ** safety

    Then normalized so the largest multiplier is 1.0 (``normalize="max"``)
    or so the mean multiplier is 1.0 (``normalize="mean"``).

    Parameters
    ----------
    R_map, A_map:
        Per-tensor sensitivity maps (output of ``compute_sensitivity_map``).
    target_classes:
        Which class names to emit multipliers for. Defaults to the six
        budget classes (``embed_tokens``, ``lm_head``, ``attention_qkv``,
        ``attention_o_proj``, ``mlp``, ``norm``).
    aggressiveness:
        Exponent applied to the (normalized) acquisition mean.
        ``aggressiveness > 1`` sharpens preference for high-A_t classes.
        ``aggressiveness < 1`` flattens it.
    safety:
        Exponent applied to the (normalized) retention mean in the
        denominator. Higher = stronger penalty on touching retention-critical
        classes.
    normalize:
        ``"max"`` -- divide all multipliers by the max so the biggest is 1.0.
        ``"mean"`` -- divide by the mean so the average is 1.0.
        Anything else raises ValueError.
    name_to_class:
        Optional pre-computed tensor-name -> class lookup. If omitted, the
        class is inferred via ``sensitivity.tensor_to_class``.
    by_class:
        Optional pre-aggregated ``{class: {"R_mean", "A_mean", ...}}`` dict
        (e.g. read from ``sensitivity_maps.json``). When supplied, it is used
        directly and ``R_map`` / ``A_map`` are only consulted to determine
        which classes were actually populated.
    eps:
        Numerical floor for ``max_R`` / ``max_A`` to avoid divide-by-zero
        when an entire map is empty or all-zero.
    """
    if target_classes is None:
        target_classes = list(DEFAULT_TARGET_CLASSES)
    if normalize not in ("max", "mean"):
        raise ValueError(
            f"normalize must be 'max' or 'mean', got {normalize!r}"
        )

    # If we don't have a pre-aggregated by_class block, compute means now.
    if by_class is not None:
        R_means = _class_means_from_by_class(by_class, "R_mean", target_classes)
        A_means = _class_means_from_by_class(by_class, "A_mean", target_classes)
    else:
        if name_to_class is None:
            # Lazy import keeps derived_policy importable in environments
            # without torch (e.g. CI policy validators).
            from .sensitivity import tensor_to_class

            all_names = set(R_map.keys()) | set(A_map.keys())
            name_to_class = {n: tensor_to_class(n) for n in all_names}
        R_means = _per_tensor_to_class_means(R_map, name_to_class, target_classes)
        A_means = _per_tensor_to_class_means(A_map, name_to_class, target_classes)

    max_R = max(R_means.values()) if R_means else 0.0
    max_A = max(A_means.values()) if A_means else 0.0
    max_R = max(max_R, eps)
    max_A = max(max_A, eps)

    raw: Dict[str, float] = {}
    for c in target_classes:
        a_norm = A_means.get(c, 0.0) / max_A
        r_norm = R_means.get(c, 0.0) / max_R

        # Guard the safety-exponent denominator: r_norm == 0 means the class
        # has no retention sensitivity at all, which means the safety term is
        # vacuous -- treat it as a tiny floor so the numerator dominates.
        a_term = max(a_norm, 0.0) ** float(aggressiveness)
        r_term = max(r_norm, eps) ** float(safety)
        raw[c] = a_term / r_term

    # Normalization step.
    vals = list(raw.values())
    if not vals:
        return {c: 0.0 for c in target_classes}

    if normalize == "max":
        denom = max(vals)
    else:  # mean
        denom = sum(vals) / len(vals)
    if denom <= 0:
        return {c: 0.0 for c in target_classes}

    return {c: float(raw[c] / denom) for c in target_classes}


def policy_from_h_map(
    H_map: Dict[str, float],
    target_classes: Optional[List[str]] = None,
    name_to_class: Optional[Dict[str, str]] = None,
    normalize: str = "max",
    by_class: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """Convenience: derive a policy directly from a precomputed H_t map.

    This is the simplest possible derivation -- per-class mean of H_t,
    normalized so the largest class gets multiplier 1.0. Equivalent to
    ``derive_policy_from_maps`` with ``aggressiveness=1, safety=1`` when
    H = A / R, but skips the re-aggregation and is exact when by_class is
    already on disk.
    """
    if target_classes is None:
        target_classes = list(DEFAULT_TARGET_CLASSES)
    if normalize not in ("max", "mean"):
        raise ValueError(
            f"normalize must be 'max' or 'mean', got {normalize!r}"
        )

    if by_class is not None:
        H_means = _class_means_from_by_class(by_class, "H_mean", target_classes)
    else:
        if name_to_class is None:
            from .sensitivity import tensor_to_class

            name_to_class = {n: tensor_to_class(n) for n in H_map.keys()}
        H_means = _per_tensor_to_class_means(H_map, name_to_class, target_classes)

    vals = list(H_means.values())
    if not vals:
        return {c: 0.0 for c in target_classes}

    if normalize == "max":
        denom = max(vals)
    else:
        denom = sum(vals) / len(vals)
    if denom <= 0:
        return {c: 0.0 for c in target_classes}
    return {c: float(H_means[c] / denom) for c in target_classes}
