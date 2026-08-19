"""TSV-Compress (Task Singular Vectors Compression) operator.

Per-layer rank-truncated SVD of task delta matrices:

    For each matrix-shaped task delta:
        Delta_l = U_l Sigma_l V_l^T   (thin SVD)
        Delta_l(k) = U_l[:, :k] Sigma_l[:k] V_l[:, :k]^T   (rank-k truncation)

In the Delta Lab framework, TSV-Compress is wrapped as a Distiller backend
(per the wrap-vs-build product repositioning, R12 v2). The existing
``generate_svd_truncated_delta`` in ``distiller.py`` does the same operation
inline against safetensors; this module exposes the operator as a
state-dict-native primitive that the new ``apply_distiller`` dispatch
surface can call without touching disk.

Reference:
    Gargiulo, A. et al. "Task Singular Vectors: Reducing Task Interference
    in Model Merging." CVPR 2025.
    Repo: github.com/AntoAndGar/task_singular_vectors

Empirical headline (Gargiulo, ViT, 20 tasks):
    rank_fraction = 0.03  ->  -1.5 pp mean accuracy
    rank_fraction = 0.10  ->  retains 99% accuracy

The Delta Lab analogue (post-budget retention on AS / UM transformer
deltas, ``runs/distiller_v1`` and ``runs/distiller_um_v1``) is consistent
with TSV's low-rank claim, framed on post-budget rather than raw axis.

Created 2026-05-04 as part of R12 v2 §5.1 actuator integration; mirrors
the public-API shape of ``delta_lab/dare.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class TSVStats:
    """Per-tensor stats from a TSV-Compress application, for diagnostic logging."""
    tensor_name: str
    original_shape: tuple
    rank_kept: int
    rank_total: int
    singular_value_energy_kept: float
    pre_compress_frobenius: float
    post_compress_frobenius: float


def _resolve_rank(rank_total: int, rank_fraction: float) -> int:
    """Map a rank fraction in [0, 1] to a positive integer rank.

    rank_fraction == 1.0 keeps the full rank (effective no-op aside from
    SVD round-trip).  rank_fraction <= 0 is a hard error.
    """
    if rank_fraction <= 0.0:
        raise ValueError(
            f"rank_fraction must be in (0, 1], got {rank_fraction}"
        )
    if rank_fraction > 1.0:
        raise ValueError(
            f"rank_fraction must be in (0, 1], got {rank_fraction}"
        )
    r = max(1, round(rank_total * rank_fraction))
    return min(r, rank_total)


def apply_tsv_compress_to_tensor(
    delta: torch.Tensor,
    rank_fraction: float,
) -> tuple[torch.Tensor, TSVStats]:
    """Apply rank-fraction truncated SVD to a single delta tensor.

    Parameters
    ----------
    delta : torch.Tensor
        The delta (donor - base) tensor to compress. Must be 2D
        (matrix-shaped) for compression to take effect; tensors of any
        other rank pass through unchanged with rank_kept == rank_total.
    rank_fraction : float
        Fraction of singular components to keep, in (0, 1]. Per Gargiulo
        et al., 0.03 is the published "aggressive" setting (-1.5 pp on
        ViT) and 0.10 retains 99% accuracy.

    Returns
    -------
    compressed_delta : torch.Tensor
        The TSV-compressed delta. Same shape and dtype as input. For 2D
        inputs, this is U[:, :r] * diag(S[:r]) @ Vh[:r, :]. For
        non-2D inputs, this is a clone of the original tensor.
    stats : TSVStats
        Per-tensor diagnostic stats. ``singular_value_energy_kept`` is
        ``sum(S[:r]^2) / sum(S^2)`` for 2D matrices, or 1.0 for tensors
        that pass through unchanged.

    Raises
    ------
    ValueError if rank_fraction is outside (0, 1].
    """
    pre_frob = float(torch.norm(delta).item())

    # Non-matrix tensors pass through unchanged.
    if delta.dim() != 2:
        stats = TSVStats(
            tensor_name="(unspecified)",
            original_shape=tuple(delta.shape),
            rank_kept=0,
            rank_total=0,
            singular_value_energy_kept=1.0,
            pre_compress_frobenius=pre_frob,
            post_compress_frobenius=pre_frob,
        )
        return delta.clone(), stats

    m, n = delta.shape
    rank_total = min(m, n)
    if rank_total == 0:
        # Degenerate empty matrix; pass through.
        stats = TSVStats(
            tensor_name="(unspecified)",
            original_shape=tuple(delta.shape),
            rank_kept=0,
            rank_total=0,
            singular_value_energy_kept=1.0,
            pre_compress_frobenius=pre_frob,
            post_compress_frobenius=pre_frob,
        )
        return delta.clone(), stats

    r = _resolve_rank(rank_total, rank_fraction)

    # Cast to float32 for SVD stability on bfloat16/float16 deltas, then
    # cast back to the original dtype on the way out.
    orig_dtype = delta.dtype
    work = delta if delta.is_floating_point() else delta.float()
    if work.dtype not in (torch.float32, torch.float64):
        work = work.float()
    U, S, Vh = torch.linalg.svd(work, full_matrices=False)

    energy_total = float((S.double() ** 2).sum().item())
    energy_kept = float((S[:r].double() ** 2).sum().item())
    energy_frac = (energy_kept / energy_total) if energy_total > 0 else 1.0

    if r >= S.numel():
        # Full rank: avoid the multiply, just round-trip.
        compressed = work.clone()
    else:
        compressed = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]

    compressed = compressed.to(dtype=orig_dtype)
    post_frob = float(torch.norm(compressed).item())

    stats = TSVStats(
        tensor_name="(unspecified)",
        original_shape=tuple(delta.shape),
        rank_kept=r,
        rank_total=rank_total,
        singular_value_energy_kept=energy_frac,
        pre_compress_frobenius=pre_frob,
        post_compress_frobenius=post_frob,
    )
    return compressed, stats


def apply_tsv_compress_to_state_dict(
    delta_state_dict: Dict[str, torch.Tensor],
    rank_fraction: float,
    *,
    parameter_filter_fn=None,
) -> tuple[Dict[str, torch.Tensor], Dict[str, TSVStats]]:
    """Apply TSV-Compress to all matrix-shaped tensors in a delta state dict.

    Parameters
    ----------
    delta_state_dict : Dict[str, torch.Tensor]
        Map from parameter name to delta tensor.
    rank_fraction : float
        Fraction of singular components to keep, in (0, 1].
    parameter_filter_fn : callable(name) -> bool, optional
        If provided, only tensors where ``filter_fn(name)`` returns True
        get TSV applied. Other tensors pass through unchanged. Default:
        all tensors.

    Returns
    -------
    new_state_dict : Dict[str, torch.Tensor]
        Same keys as input; values are TSV-compressed where the filter
        admitted AND the tensor was 2D, else identity.
    stats : Dict[str, TSVStats]
        Per-tensor stats (only for tensors where TSV was actually applied
        — i.e., 2D float tensors that passed the filter).
    """
    new_state: Dict[str, torch.Tensor] = {}
    all_stats: Dict[str, TSVStats] = {}
    for name, tensor in delta_state_dict.items():
        if parameter_filter_fn is not None and not parameter_filter_fn(name):
            new_state[name] = tensor
            continue
        if not torch.is_floating_point(tensor):
            new_state[name] = tensor
            continue
        if tensor.dim() != 2:
            # Non-matrix tensors are explicitly out of TSV scope; pass
            # through. We do NOT generate stats for these (mirrors the
            # behavior of dare.py's "DARE applied" filter).
            new_state[name] = tensor
            continue
        new_tensor, stats = apply_tsv_compress_to_tensor(
            tensor, rank_fraction
        )
        stats.tensor_name = name
        new_state[name] = new_tensor
        all_stats[name] = stats
    return new_state, all_stats


def tsv_compress_summary(stats: Dict[str, TSVStats]) -> Dict[str, float]:
    """Aggregate per-tensor TSVStats into summary scalars for logging."""
    if not stats:
        return {
            "n_tensors": 0,
            "total_rank_kept": 0,
            "total_rank_total": 0,
            "mean_rank_fraction": 0.0,
            "mean_singular_value_energy_kept": 0.0,
            "total_pre_compress_frobenius": 0.0,
            "total_post_compress_frobenius": 0.0,
        }
    n = len(stats)
    rank_total_sum = sum(s.rank_total for s in stats.values())
    rank_kept_sum = sum(s.rank_kept for s in stats.values())
    mean_rank_frac = (
        rank_kept_sum / rank_total_sum if rank_total_sum > 0 else 0.0
    )
    return {
        "n_tensors": n,
        "total_rank_kept": rank_kept_sum,
        "total_rank_total": rank_total_sum,
        "mean_rank_fraction": mean_rank_frac,
        "mean_singular_value_energy_kept": sum(
            s.singular_value_energy_kept for s in stats.values()
        ) / n,
        "total_pre_compress_frobenius": sum(
            s.pre_compress_frobenius ** 2 for s in stats.values()
        ) ** 0.5,
        "total_post_compress_frobenius": sum(
            s.post_compress_frobenius ** 2 for s in stats.values()
        ) ** 0.5,
    }


__all__ = [
    "TSVStats",
    "apply_tsv_compress_to_tensor",
    "apply_tsv_compress_to_state_dict",
    "tsv_compress_summary",
]
