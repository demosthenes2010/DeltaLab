"""Streaming delta computation and fingerprinting for the Delta Lab.

Computes per-tensor and global metrics between a base model and one or more
donor fine-tunes, without loading full checkpoints into memory.  All norm
accumulations are performed in FP64 to avoid floating-point drift across
hundreds of tensors.

Typical usage::

    from delta_lab.hf_io import SafetensorsReader
    from delta_lab.tensor_stream import build_donor_fingerprint

    with SafetensorsReader(base_dir) as base, \\
         SafetensorsReader(donor_dir) as donor:
        fp = build_donor_fingerprint(
            base_reader=base,
            donor_reader=donor,
            donor_id="my-finetune",
            base_id="Llama-3.1-8B",
        )
"""
from __future__ import annotations

import logging
import math
import statistics
from collections import defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import torch

from .schemas import (
    DonorFingerprint,
    LayerMetric,
    TensorClass,
    TensorMetric,
    classify_tensor,
)

if TYPE_CHECKING:
    from .hf_io import SafetensorsReader

logger = logging.getLogger(__name__)

# torch.quantile has an internal element-count ceiling that varies by version.
# For tensors larger than this limit we use random sampling before computing
# percentiles.  1M samples give tight estimates for p99/p999.
_QUANTILE_SAMPLE_LIMIT = 1 << 20  # 1,048,576


# ---------------------------------------------------------------------------
# Per-tensor metric computation
# ---------------------------------------------------------------------------

def compute_tensor_metric(
    name: str,
    w_base: torch.Tensor,
    w_donor: torch.Tensor,
) -> TensorMetric:
    """Compute delta metrics for a single tensor.

    Both tensors are cast to FP32 for the subtraction, and norm accumulation
    is done in FP64 to prevent precision loss.

    Args:
        name: Fully-qualified tensor name.
        w_base: Base model tensor (any dtype).
        w_donor: Donor model tensor (must have the same shape as *w_base*).

    Returns:
        Populated :class:`TensorMetric`.

    Raises:
        ValueError: If shapes do not match.
    """
    if w_base.shape != w_donor.shape:
        raise ValueError(
            f"Shape mismatch for tensor '{name}': "
            f"base={list(w_base.shape)}, donor={list(w_donor.shape)}"
        )

    tc, layer_idx = classify_tensor(name)

    # Cast to fp32 for safe arithmetic.
    base_f = w_base.float()
    donor_f = w_donor.float()
    delta = donor_f - base_f

    # Norms -- accumulate in fp64 then take sqrt.
    delta_norm_sq = delta.pow(2).sum().double().item()
    delta_norm = math.sqrt(delta_norm_sq)

    base_norm_sq = base_f.pow(2).sum().double().item()
    base_norm = math.sqrt(base_norm_sq)

    donor_norm_sq = donor_f.pow(2).sum().double().item()
    donor_norm = math.sqrt(donor_norm_sq)

    relative_norm = delta_norm / (base_norm + 1e-10)

    # Distribution statistics on |delta|.
    abs_delta = delta.abs().flatten()

    delta_mean = delta.mean().item()
    delta_std = delta.std().item() if delta.numel() > 1 else 0.0

    # Percentiles.  torch.quantile has an internal size limit (varies by
    # version); for very large tensors (e.g. embed_tokens at ~525M elements)
    # we sample down to _QUANTILE_SAMPLE_LIMIT elements first.
    quantiles = torch.tensor([0.50, 0.95, 0.99, 0.999], dtype=torch.float64)
    if abs_delta.numel() > _QUANTILE_SAMPLE_LIMIT:
        idx = torch.randint(0, abs_delta.numel(), size=(_QUANTILE_SAMPLE_LIMIT,), device=abs_delta.device)
        sample = abs_delta[idx]
        pvals = torch.quantile(sample.double(), quantiles).tolist()
    elif abs_delta.numel() > 0:
        pvals = torch.quantile(abs_delta.double(), quantiles).tolist()
    else:
        pvals = [0.0, 0.0, 0.0, 0.0]

    max_abs = abs_delta.max().item() if abs_delta.numel() > 0 else 0.0

    return TensorMetric(
        tensor_name=name,
        tensor_shape=list(w_base.shape),
        tensor_class=tc,
        layer_index=layer_idx,
        delta_norm=delta_norm,
        delta_relative_norm=relative_norm,
        delta_mean=delta_mean,
        delta_std=delta_std,
        delta_abs_p50=pvals[0],
        delta_abs_p95=pvals[1],
        delta_abs_p99=pvals[2],
        delta_abs_p999=pvals[3],
        delta_max_abs=max_abs,
        base_norm=base_norm,
        donor_norm=donor_norm,
    )


# ---------------------------------------------------------------------------
# Cross-donor pairwise metrics
# ---------------------------------------------------------------------------

def sign_agreement(delta_a: torch.Tensor, delta_b: torch.Tensor) -> float:
    """Fraction of elements where ``sign(delta_A) == sign(delta_B)``.

    Both inputs should already be delta tensors (donor - base) in FP32.
    Elements where both deltas are exactly zero count as agreement.

    Args:
        delta_a: First donor delta tensor.
        delta_b: Second donor delta tensor.

    Returns:
        Sign agreement ratio in [0, 1].
    """
    return (torch.sign(delta_a) == torch.sign(delta_b)).float().mean().item()


def cosine_similarity(delta_a: torch.Tensor, delta_b: torch.Tensor,
                      eps: float = 1e-10) -> float:
    """Cosine similarity between two delta tensors.

    Computation is done in FP64 for the dot product and norms.

    Args:
        delta_a: First donor delta (any shape, will be flattened).
        delta_b: Second donor delta (same shape).
        eps: Epsilon to prevent division by zero.

    Returns:
        Cosine similarity in [-1, 1].
    """
    a = delta_a.flatten().double()
    b = delta_b.flatten().double()
    dot = (a * b).sum()
    norm_a = a.pow(2).sum().sqrt()
    norm_b = b.pow(2).sum().sqrt()
    denom = norm_a * norm_b + eps
    return (dot / denom).item()


# ---------------------------------------------------------------------------
# Gini concentration
# ---------------------------------------------------------------------------

def gini_concentration(values: Sequence[float], eps: float = 1e-10) -> float:
    """Compute the Gini coefficient over a set of non-negative values.

    Delegates to the canonical :func:`fingerprints.gini` implementation
    (vectorized numpy). The *eps* parameter is accepted for API
    compatibility but not forwarded.
    """
    from .fingerprints import gini
    return gini(values)


# ---------------------------------------------------------------------------
# Global accumulator
# ---------------------------------------------------------------------------

class _GlobalAccumulator:
    """Accumulates running totals across tensors for global metric computation.

    All squared-norm sums are kept in Python float (FP64) to prevent
    precision loss when summing across hundreds of tensors.
    """

    def __init__(self) -> None:
        self.global_delta_norm_sq: float = 0.0
        self.global_base_norm_sq: float = 0.0

        # Per-TensorClass accumulators for share computation.
        self.class_delta_norm_sq: Dict[TensorClass, float] = defaultdict(float)

        # Per-layer accumulators.
        self.layer_delta_norm_sq: Dict[int, float] = defaultdict(float)
        self.layer_base_norm_sq: Dict[int, float] = defaultdict(float)
        self.layer_class_norm_sq: Dict[Tuple[int, str], float] = defaultdict(float)

        # Collector for per-tensor delta norms (for Gini, median, etc.)
        self.tensor_delta_norms: List[float] = []
        self.tensor_relative_norms: List[float] = []
        self.num_near_zero: int = 0

    def update(self, metric: TensorMetric) -> None:
        """Incorporate one tensor's metrics into the running totals."""
        dn_sq = metric.delta_norm ** 2
        bn_sq = metric.base_norm ** 2

        self.global_delta_norm_sq += dn_sq
        self.global_base_norm_sq += bn_sq

        tc = metric.tensor_class
        self.class_delta_norm_sq[tc] += dn_sq

        li = metric.layer_index
        if li >= 0:
            self.layer_delta_norm_sq[li] += dn_sq
            self.layer_base_norm_sq[li] += bn_sq

            # Classify into attention / mlp / norm for per-layer shares.
            group = _tensor_class_group(tc)
            self.layer_class_norm_sq[(li, group)] += dn_sq

        self.tensor_delta_norms.append(metric.delta_norm)
        self.tensor_relative_norms.append(metric.delta_relative_norm)

        if metric.delta_norm < 1e-12:
            self.num_near_zero += 1

    def finalize(self) -> Dict[str, float]:
        """Compute final global scalars from accumulated totals.

        Returns a dict with keys: global_delta_norm, global_relative_delta_norm,
        mean_relative, median_relative, max_relative, delta_gini, and
        per-TensorClass shares.
        """
        g_delta = math.sqrt(self.global_delta_norm_sq)
        g_base = math.sqrt(self.global_base_norm_sq)
        g_rel = g_delta / (g_base + 1e-10)

        result: Dict[str, float] = {
            "global_delta_norm": g_delta,
            "global_relative_delta_norm": g_rel,
            "num_tensors_changed": sum(
                1 for d in self.tensor_delta_norms if d > 1e-12
            ),
            "num_tensors_near_zero": self.num_near_zero,
        }

        if self.tensor_relative_norms:
            result["mean_relative"] = statistics.mean(self.tensor_relative_norms)
            result["median_relative"] = statistics.median(self.tensor_relative_norms)
            result["max_relative"] = max(self.tensor_relative_norms)
        else:
            result["mean_relative"] = 0.0
            result["median_relative"] = 0.0
            result["max_relative"] = 0.0

        result["delta_gini"] = gini_concentration(self.tensor_delta_norms)

        # Per-class shares (fraction of total delta energy).
        total_sq = self.global_delta_norm_sq + 1e-30
        for tc in TensorClass:
            result[f"share_{tc.value}"] = self.class_delta_norm_sq.get(tc, 0.0) / total_sq

        return result

    def build_layer_metrics(self) -> List[LayerMetric]:
        """Build per-layer metric summaries."""
        total_sq = self.global_delta_norm_sq + 1e-30
        layers: List[LayerMetric] = []

        for li in sorted(self.layer_delta_norm_sq.keys()):
            ld_sq = self.layer_delta_norm_sq[li]
            lb_sq = self.layer_base_norm_sq.get(li, 0.0)
            ld = math.sqrt(ld_sq)
            lb = math.sqrt(lb_sq)

            attn_sq = sum(
                self.layer_class_norm_sq.get((li, g), 0.0)
                for g in ("attention",)
            )
            mlp_sq = sum(
                self.layer_class_norm_sq.get((li, g), 0.0)
                for g in ("mlp",)
            )
            norm_sq = sum(
                self.layer_class_norm_sq.get((li, g), 0.0)
                for g in ("norm",)
            )
            layer_total_sq = ld_sq + 1e-30

            layers.append(LayerMetric(
                layer_index=li,
                layer_delta_norm=ld,
                layer_relative_delta_norm=ld / (lb + 1e-10),
                layer_delta_share=ld_sq / total_sq,
                attention_share=attn_sq / layer_total_sq,
                mlp_share=mlp_sq / layer_total_sq,
                norm_share=norm_sq / layer_total_sq,
            ))

        return layers


def _tensor_class_group(tc: TensorClass) -> str:
    """Map a TensorClass to a coarse group name for layer-share computation."""
    _attention = {
        TensorClass.ATTENTION_Q, TensorClass.ATTENTION_K,
        TensorClass.ATTENTION_V, TensorClass.ATTENTION_O,
    }
    _mlp = {TensorClass.MLP_GATE, TensorClass.MLP_UP, TensorClass.MLP_DOWN}
    _norm = {TensorClass.NORM}

    if tc in _attention:
        return "attention"
    if tc in _mlp:
        return "mlp"
    if tc in _norm:
        return "norm"
    return "other"


# ---------------------------------------------------------------------------
# Fingerprint builder
# ---------------------------------------------------------------------------

def build_donor_fingerprint(
    base_reader: "SafetensorsReader",
    donor_reader: "SafetensorsReader",
    donor_id: str,
    base_id: str,
    other_donor_readers: Optional[Dict[str, "SafetensorsReader"]] = None,
    device: str = "cpu",
) -> DonorFingerprint:
    """Build a complete DonorFingerprint by streaming through base and donor.

    Iterates over the *intersection* of tensor names present in both the base
    and donor weight maps.  For each tensor:
      - Loads base and donor copies (one tensor at a time).
      - Computes per-tensor metrics (norm, percentiles, etc.).
      - Optionally computes cross-donor sign agreement and cosine similarity
        if *other_donor_readers* are provided.
      - Accumulates global running totals in FP64.

    After the loop, aggregates layer-level metrics, computes shares and Gini.

    Args:
        base_reader: Opened :class:`SafetensorsReader` for the base model.
        donor_reader: Opened :class:`SafetensorsReader` for the donor model.
        donor_id: Identifier for the donor.
        base_id: Identifier for the base.
        other_donor_readers: Optional dict ``{other_donor_id: reader}`` for
            computing pairwise cross-donor metrics (sign agreement, cosine).
            Each reader must be opened by the caller.
        device: Device to load tensors onto for computation.

    Returns:
        Fully-populated :class:`DonorFingerprint`.

    Raises:
        ValueError: If a tensor's shape differs between base and donor.
    """
    base_names = set(base_reader.tensor_names())
    donor_names = set(donor_reader.tensor_names())
    common_names = sorted(base_names & donor_names)

    if base_names != donor_names:
        only_base = base_names - donor_names
        only_donor = donor_names - base_names
        if only_base:
            logger.warning(
                "Donor '%s' is missing %d tensors present in base: %s...",
                donor_id, len(only_base), sorted(only_base)[:3],
            )
        if only_donor:
            logger.warning(
                "Donor '%s' has %d extra tensors not in base: %s...",
                donor_id, len(only_donor), sorted(only_donor)[:3],
            )

    other_readers = other_donor_readers or {}

    accum = _GlobalAccumulator()
    tensor_metrics: List[TensorMetric] = []

    for name in common_names:
        w_base = base_reader.get_tensor(name, device=device)
        w_donor = donor_reader.get_tensor(name, device=device)

        metric = compute_tensor_metric(name, w_base, w_donor)

        # Cross-donor pairwise metrics.
        if other_readers:
            delta_primary = w_donor.float() - w_base.float()
            for other_id, other_reader in other_readers.items():
                other_names = set(other_reader.tensor_names())
                if name not in other_names:
                    continue
                w_other = other_reader.get_tensor(name, device=device)
                if w_other.shape != w_base.shape:
                    logger.warning(
                        "Shape mismatch with other donor '%s' on tensor '%s', "
                        "skipping pairwise metrics.",
                        other_id, name,
                    )
                    continue
                delta_other = w_other.float() - w_base.float()
                metric.sign_agreement[other_id] = sign_agreement(
                    delta_primary, delta_other,
                )
                metric.cosine_with_other_donors[other_id] = cosine_similarity(
                    delta_primary, delta_other,
                )
                # Free the other donor tensor immediately.
                del delta_other, w_other

            del delta_primary

        accum.update(metric)
        tensor_metrics.append(metric)

        # Free tensors to keep memory bounded to one tensor at a time.
        del w_base, w_donor

    # Finalize global metrics.
    globals_ = accum.finalize()
    layer_metrics = accum.build_layer_metrics()

    # Compute top-level shares from class accumulators.
    embed_share = globals_.get(f"share_{TensorClass.EMBED_TOKENS.value}", 0.0)
    lm_head_share = globals_.get(f"share_{TensorClass.LM_HEAD.value}", 0.0)

    attn_classes = [
        TensorClass.ATTENTION_Q, TensorClass.ATTENTION_K,
        TensorClass.ATTENTION_V, TensorClass.ATTENTION_O,
    ]
    attention_share = sum(
        globals_.get(f"share_{tc.value}", 0.0) for tc in attn_classes
    )

    mlp_classes = [TensorClass.MLP_GATE, TensorClass.MLP_UP, TensorClass.MLP_DOWN]
    mlp_share = sum(globals_.get(f"share_{tc.value}", 0.0) for tc in mlp_classes)

    norm_share = globals_.get(f"share_{TensorClass.NORM.value}", 0.0)

    return DonorFingerprint(
        donor_id=donor_id,
        base_id=base_id,
        global_delta_norm=globals_["global_delta_norm"],
        global_relative_delta_norm=globals_["global_relative_delta_norm"],
        num_tensors_changed=int(globals_["num_tensors_changed"]),
        num_tensors_near_zero=accum.num_near_zero,
        mean_tensor_relative_drift=globals_["mean_relative"],
        median_tensor_relative_drift=globals_["median_relative"],
        max_tensor_relative_drift=globals_["max_relative"],
        delta_gini=globals_["delta_gini"],
        embedding_share=embed_share,
        lm_head_share=lm_head_share,
        attention_share=attention_share,
        mlp_share=mlp_share,
        norm_share=norm_share,
        tensor_metrics=tensor_metrics,
        layer_metrics=layer_metrics,
    )


def stream_donor_fingerprint(
    base_path: str,
    donor_path: str,
    donor_id: str = "",
    base_id: str = "",
) -> List[TensorMetric]:
    """Convenience wrapper: stream tensor metrics from checkpoint paths.

    Opens SafetensorsReader for base and donor, streams per-tensor metrics,
    and returns the list of TensorMetric objects. For full fingerprinting
    including cross-donor metrics, use build_donor_fingerprint directly.
    """
    from .hf_io import SafetensorsReader, resolve_model_path

    base_dir = resolve_model_path(base_path)
    donor_dir = resolve_model_path(donor_path)

    with SafetensorsReader(base_dir) as base_reader, \
         SafetensorsReader(donor_dir) as donor_reader:

        base_names = set(base_reader.tensor_names())
        donor_names = set(donor_reader.tensor_names())
        common = sorted(base_names & donor_names)

        metrics: List[TensorMetric] = []
        for name in common:
            w_base = base_reader.get_tensor(name)
            w_donor = donor_reader.get_tensor(name)
            if w_base.shape != w_donor.shape:
                del w_base, w_donor
                continue
            tm = compute_tensor_metric(name, w_base, w_donor)
            metrics.append(tm)
            del w_base, w_donor

    return metrics
