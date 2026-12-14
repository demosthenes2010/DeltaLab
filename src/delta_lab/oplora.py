"""OPLoRA - Orthogonal Projection LoRA actuator + rho_k diagnostic.

Implements the orthogonal-projection-LoRA construction from Xiong & Xie
(AAAI 2026; arXiv 2510.13003) and the companion ``rho_k`` per-tensor
diagnostic. Both are offline scaffolding used by the Delta Lab as:

- A new actuator option (``C1``) for the PD-Tune training-time
  chronometer (see R12 v2 Track A, ``docs/COMPETITIVE_LANDSCAPE.md`` §2.2).
- A per-tensor diagnostic that Cartography can compute alongside the
  existing ``H_t`` decomposition.

OPLoRA construction
-------------------

Given a frozen base weight ``W`` (shape ``(m, n)``), compute

::

    W = U Sigma V^T               (full SVD, economy form)
    U_k = U[:, :rank_k]           (top-k left singular vectors)
    V_k = V[:, :rank_k]           (top-k right singular vectors)
    P_L = I_m - U_k @ U_k^T       (projector to orthogonal complement, left)
    P_R = I_n - V_k @ V_k^T       (projector to orthogonal complement, right)
    DeltaW_proj = P_L @ DeltaW @ P_R

This guarantees the projected ``DeltaW`` lies in the orthogonal complement
of the top-``k`` singular subspace of ``W``, which the paper's experiments
correlate with reduced forgetting.

rho_k diagnostic
----------------

::

    rho_k(W, DeltaW) = ||DeltaW - P_L @ DeltaW @ P_R||_F  /  ||DeltaW||_F

The numerator is the Frobenius mass the OPLoRA projection removes: the
top-``k`` block and both cross blocks. v2.0.0 counted only the top-``k``
block, ``||U_k^T DeltaW V_k||_F``. Bounded in [0, 1].
``rho_k = 0`` means ``DeltaW`` is fully in the orthogonal complement
(OPLoRA-style); ``rho_k = 1`` means the projection removes all of
``DeltaW`` (maximum interference).

Numerical notes
---------------

``compute_orthogonal_projectors`` and ``compute_rho_k`` default to float64;
``OPLoRAConfig`` defaults to float32 and the factorized path. The project's production
weights are BF16; the SVD precision floor of BF16 (~3e-3 relative) is
not adequate for stable orthogonal projectors, so ``compute_orthogonal_projectors``
upcasts to float64, computes the projectors, and the caller is free to
downcast the result. This matches the math invariants the unit tests
check (idempotence, symmetry) within tight tolerances.

No model loads occur in this module. Everything operates on raw
``torch.Tensor`` values.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, Optional, Tuple

import math

import torch


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class OPLoRAConfig:
    """Configuration for the OPLoRA actuator.

    Attributes
    ----------
    rank_k:
        Number of top singular vectors to protect. The orthogonal
        complement of these directions is the subspace LoRA updates are
        constrained to. ``rank_k = 0`` is a no-op (projector becomes
        identity). The actual rank used per layer is clamped to
        ``min(rank_k, min(m, n))`` and reported in ``OPLoRAStats``.
    target_modules:
        Substrings used to match parameter names in the LoRA delta state
        dict. Defaults mirror the project's standard LoRA targets.
    apply_to_all_matched:
        If True, every base-weight tensor whose name contains any
        ``target_modules`` substring gets a projector applied. If False,
        only those that also appear in the LoRA delta state dict get
        projected (others pass through unchanged).
    svd_dtype:
        Precision used for the SVD computation. Defaults to float32 (float64
        in v2.0.0); pass float64 for the tightest projector invariants.
        Callers materialise back to whatever dtype the deltas live in.
    """

    rank_k: int = 8
    target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    apply_to_all_matched: bool = False
    svd_dtype: torch.dtype = torch.float32

    def to_dict(self) -> Dict[str, object]:
        """JSON-serialisable representation (omits ``svd_dtype``)."""
        d = asdict(self)
        # ``torch.dtype`` is not JSON-friendly; record by name.
        d["svd_dtype"] = str(self.svd_dtype).replace("torch.", "")
        d["target_modules"] = list(self.target_modules)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "OPLoRAConfig":
        """Reconstruct an OPLoRAConfig from a ``to_dict`` payload."""
        kwargs: Dict[str, object] = {}
        kwargs["rank_k"] = int(data.get("rank_k", 8))
        tm = data.get("target_modules")
        if tm is not None:
            kwargs["target_modules"] = tuple(tm)
        kwargs["apply_to_all_matched"] = bool(data.get("apply_to_all_matched", False))
        dtype_str = data.get("svd_dtype")
        if isinstance(dtype_str, str):
            mapping = {
                "float64": torch.float64, "float32": torch.float32,
                "float16": torch.float16, "bfloat16": torch.bfloat16,
            }
            kwargs["svd_dtype"] = mapping.get(dtype_str, torch.float64)
        return cls(**kwargs)


@dataclass
class OPLoRAStats:
    """Per-layer telemetry from an OPLoRA application.

    All maps are keyed by the base-weight tensor name (matching the
    layer name in the supplied state dict).
    """

    rank_k_used: Dict[str, int] = field(default_factory=dict)
    pre_projection_frobenius: Dict[str, float] = field(default_factory=dict)
    post_projection_frobenius: Dict[str, float] = field(default_factory=dict)
    top_k_singular_share: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """JSON-serialisable representation."""
        return {
            "rank_k_used": dict(self.rank_k_used),
            "pre_projection_frobenius": dict(self.pre_projection_frobenius),
            "post_projection_frobenius": dict(self.post_projection_frobenius),
            "top_k_singular_share": dict(self.top_k_singular_share),
        }


# ---------------------------------------------------------------------------
# Core math primitives
# ---------------------------------------------------------------------------


def _resolve_rank_k(rank_k: int, m: int, n: int) -> int:
    """Clamp the requested rank to a valid range for an ``(m, n)`` matrix.

    The number of non-trivial singular triplets is ``min(m, n)``. Asking
    for more is benign but cannot give us extra basis vectors; clip.
    """
    if rank_k < 0:
        raise ValueError(f"rank_k must be non-negative; got {rank_k}")
    return int(min(rank_k, min(m, n)))


def _top_k_singular_share(s: torch.Tensor, rank_k_used: int) -> float:
    """Fraction of squared-singular-value mass captured by the top ``k``.

    ``s`` is a 1-D tensor of singular values (descending, as returned by
    ``torch.linalg.svd``). Returns 0.0 if ``s`` is all zeros, and 1.0
    if ``rank_k_used`` matches the support.
    """
    if s.numel() == 0:
        return 0.0
    s_sq = s.to(torch.float64).pow(2)
    total = s_sq.sum().item()
    if total <= 0.0 or not math.isfinite(total):
        return 0.0
    if rank_k_used <= 0:
        return 0.0
    head = s_sq[:rank_k_used].sum().item()
    return float(head / total)


def compute_orthogonal_basis(
    base_weight: torch.Tensor,
    rank_k: int,
    *,
    svd_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-``k`` left/right singular bases ``(U_k, V_k, S)`` without
    materializing dense ``(m, m)`` / ``(n, n)`` projectors.

    Uses ``torch.svd_lowrank`` for large matrices when ``rank_k`` is small
    relative to ``min(m, n)``, and exact economy SVD otherwise.
    """
    if base_weight.dim() != 2:
        raise ValueError(
            f"compute_orthogonal_basis expects a 2-D base_weight; "
            f"got shape {tuple(base_weight.shape)}"
        )
    m, n = base_weight.shape
    rank_k_used = _resolve_rank_k(rank_k, m, n)
    W = base_weight.detach().to(svd_dtype)

    if rank_k_used == 0:
        empty_u = torch.zeros((m, 0), dtype=svd_dtype, device=W.device)
        empty_v = torch.zeros((n, 0), dtype=svd_dtype, device=W.device)
        empty_s = torch.zeros((0,), dtype=svd_dtype, device=W.device)
        return empty_u, empty_v, empty_s

    min_dim = min(m, n)
    if min_dim >= 256 and rank_k_used <= min_dim // 4:
        q = min(min_dim, rank_k_used + max(8, rank_k_used))
        U, S, V = torch.svd_lowrank(W, q=q, niter=4)
        U_k = U[:, :rank_k_used]
        V_k = V[:, :rank_k_used]
        return U_k, V_k, S

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    U_k = U[:, :rank_k_used]
    V_k = Vh[:rank_k_used, :].transpose(-1, -2)
    return U_k, V_k, S


def project_lora_update_factorized(
    delta_W: torch.Tensor,
    U_k: torch.Tensor,
    V_k: torch.Tensor,
) -> torch.Tensor:
    """Apply ``(I - U_k U_k^T) @ DeltaW @ (I - V_k V_k^T)`` in O(m*n*k) without
    allocating dense ``(m, m)`` or ``(n, n)`` projector matrices.
    """
    if delta_W.dim() != 2:
        raise ValueError(
            f"project_lora_update_factorized expects a 2-D delta_W; got shape "
            f"{tuple(delta_W.shape)}"
        )
    if U_k.numel() == 0 or V_k.numel() == 0:
        return delta_W.clone()
    work_dtype = U_k.dtype
    D = delta_W.to(work_dtype)
    D_left = D - U_k @ (U_k.transpose(-1, -2) @ D)
    out = D_left - (D_left @ V_k) @ V_k.transpose(-1, -2)
    return out.to(delta_W.dtype)


def compute_orthogonal_projectors(
    base_weight: torch.Tensor,
    rank_k: int,
    *,
    svd_dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the OPLoRA orthogonal projectors ``(P_L, P_R)`` for ``W``.

    ``P_L = I_m - U_k U_k^T`` projects the row space of ``DeltaW`` away
    from the top-``k`` left singular subspace of ``W``; ``P_R`` does the
    analogous job on the right via ``V_k``.

    Parameters
    ----------
    base_weight:
        2-D tensor ``W`` of shape ``(m, n)``. Higher-precision SVD is
        used internally regardless of input dtype.
    rank_k:
        Number of top singular directions to project away. Clipped to
        ``min(rank_k, min(m, n))``. ``rank_k == 0`` returns identity
        projectors.
    svd_dtype:
        Precision used for the SVD computation. ``torch.float64`` is the
        default to keep the idempotence invariants tight.

    Returns
    -------
    P_L: ``(m, m)`` tensor (in ``svd_dtype``).
    P_R: ``(n, n)`` tensor (in ``svd_dtype``).

    Raises
    ------
    ValueError if ``base_weight`` is not 2-D, or ``rank_k`` is negative.
    """
    if base_weight.dim() != 2:
        raise ValueError(
            f"compute_orthogonal_projectors expects a 2-D base_weight; "
            f"got shape {tuple(base_weight.shape)}"
        )
    m, n = base_weight.shape
    rank_k_used = _resolve_rank_k(rank_k, m, n)

    W = base_weight.detach().to(svd_dtype)

    if rank_k_used == 0:
        # No directions to subtract -> identity projectors.
        P_L = torch.eye(m, dtype=svd_dtype, device=W.device)
        P_R = torch.eye(n, dtype=svd_dtype, device=W.device)
        return P_L, P_R

    # Economy SVD: U is (m, r), Vh is (r, n) with r = min(m, n).
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    U_k = U[:, :rank_k_used]                  # (m, k)
    V_k = Vh[:rank_k_used, :].transpose(-1, -2)  # (n, k)

    eye_m = torch.eye(m, dtype=svd_dtype, device=W.device)
    eye_n = torch.eye(n, dtype=svd_dtype, device=W.device)
    P_L = eye_m - (U_k @ U_k.transpose(-1, -2))
    P_R = eye_n - (V_k @ V_k.transpose(-1, -2))
    return P_L, P_R


def project_lora_update(
    delta_W: torch.Tensor,
    P_L: torch.Tensor,
    P_R: torch.Tensor,
) -> torch.Tensor:
    """Apply the OPLoRA projection ``P_L @ DeltaW @ P_R``.

    All three tensors are temporarily promoted to ``P_L.dtype`` for the
    matrix multiplications, then the result is cast back to the original
    dtype of ``delta_W`` so downstream pipelines (BF16 production
    weights, fp32 accumulators, etc.) see a same-dtype tensor.

    Parameters
    ----------
    delta_W:
        2-D tensor of shape ``(m, n)``.
    P_L:
        ``(m, m)`` projector, returned by ``compute_orthogonal_projectors``.
    P_R:
        ``(n, n)`` projector, returned by ``compute_orthogonal_projectors``.

    Returns
    -------
    The projected ``DeltaW`` in the original dtype of the input.
    """
    if delta_W.dim() != 2:
        raise ValueError(
            f"project_lora_update expects a 2-D delta_W; got shape "
            f"{tuple(delta_W.shape)}"
        )
    m, n = delta_W.shape
    if P_L.shape != (m, m):
        raise ValueError(
            f"P_L shape {tuple(P_L.shape)} incompatible with "
            f"delta_W rows {m}"
        )
    if P_R.shape != (n, n):
        raise ValueError(
            f"P_R shape {tuple(P_R.shape)} incompatible with "
            f"delta_W cols {n}"
        )

    work_dtype = P_L.dtype
    out = (P_L.to(work_dtype) @ delta_W.to(work_dtype)) @ P_R.to(work_dtype)
    return out.to(delta_W.dtype)


# ---------------------------------------------------------------------------
# rho_k diagnostic
# ---------------------------------------------------------------------------


def compute_rho_k(
    base_weight: torch.Tensor,
    delta_W: torch.Tensor,
    rank_k: int,
    *,
    svd_dtype: torch.dtype = torch.float64,
) -> float:
    """Compute the ``rho_k`` interference fraction for ``DeltaW`` w.r.t. ``W``.

    ``rho_k = ||DeltaW - P_L DeltaW P_R||_F / ||DeltaW||_F``, where
    ``P_L = I - U_k U_k^T``, ``P_R = I - V_k V_k^T`` and ``U_k, V_k`` are the top-``k`` singular vectors of ``W``. Higher values mean
    ``DeltaW`` overlaps more with the dominant directions of the frozen
    base weight, which the OPLoRA paper correlates with forgetting.

    Returns
    -------
    A Python float in ``[0, 1]``. Returns 0.0 when ``||DeltaW||_F == 0``
    (no interference because there's no update).

    Notes
    -----
    ``DeltaW -> P_L DeltaW P_R`` is an orthogonal projection under the
    Frobenius inner product, so the removed part is no larger than ``DeltaW``,

    so ``rho_k in [0, 1]``.
    """
    if base_weight.dim() != 2:
        raise ValueError(
            f"compute_rho_k expects a 2-D base_weight; got shape "
            f"{tuple(base_weight.shape)}"
        )
    if delta_W.dim() != 2:
        raise ValueError(
            f"compute_rho_k expects a 2-D delta_W; got shape "
            f"{tuple(delta_W.shape)}"
        )
    if delta_W.shape != base_weight.shape:
        raise ValueError(
            f"compute_rho_k requires matching shapes; base "
            f"{tuple(base_weight.shape)} vs delta {tuple(delta_W.shape)}"
        )

    m, n = base_weight.shape
    rank_k_used = _resolve_rank_k(rank_k, m, n)

    W = base_weight.detach().to(svd_dtype)
    D = delta_W.detach().to(svd_dtype)

    denom_sq = D.pow(2).sum().item()
    if denom_sq <= 0.0 or not math.isfinite(denom_sq):
        return 0.0
    denom = math.sqrt(denom_sq)

    if rank_k_used == 0:
        # No top-k subspace to project onto.
        return 0.0

    # Compute top-k singular basis without materializing dense (m,m)/(n,n) projectors.
    U_k, V_k, _S = compute_orthogonal_basis(W, rank_k_used, svd_dtype=svd_dtype)

    # Full interference norm removed by OPLoRA projection P_L D P_R:
    # captures U_k V_k, U_k V_perp, and U_perp V_k components together.
    D_left = D - U_k @ (U_k.transpose(-1, -2) @ D)
    D_proj = D_left - (D_left @ V_k) @ V_k.transpose(-1, -2)
    D_removed = D - D_proj
    numer = math.sqrt(max(0.0, D_removed.pow(2).sum().item()))

    if denom <= 0.0:
        return 0.0
    rho = numer / denom
    # Clamp tiny float noise back into the analytic bound.
    if rho < 0.0:
        return 0.0
    if rho > 1.0:
        return 1.0
    return float(rho)


def compute_rho_k_per_tensor(
    base_state_dict: Dict[str, torch.Tensor],
    delta_state_dict: Dict[str, torch.Tensor],
    rank_k: int,
    *,
    svd_dtype: torch.dtype = torch.float64,
    target_modules: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Compute ``rho_k`` for every tensor present in both state dicts.

    Parameters
    ----------
    base_state_dict:
        Frozen base weights; values are 2-D ``torch.Tensor`` (other
        shapes are silently skipped, since ``rho_k`` is defined for
        matrices).
    delta_state_dict:
        Tensor deltas (typically the materialised LoRA update). Keys
        not present in ``base_state_dict`` are skipped.
    rank_k:
        Top-``k`` singular subspace size for the diagnostic.
    svd_dtype:
        Precision used for the SVD; defaults to float64.
    target_modules:
        If provided, only keys whose name contains any of these
        substrings are included. Default: all matching keys.

    Returns
    -------
    Dict mapping tensor name to its scalar ``rho_k`` value.
    """
    out: Dict[str, float] = {}
    targets: Optional[Tuple[str, ...]] = (
        tuple(target_modules) if target_modules is not None else None
    )

    for name, delta in delta_state_dict.items():
        if name not in base_state_dict:
            continue
        if targets is not None and not any(t in name for t in targets):
            continue
        base = base_state_dict[name]
        if base.dim() != 2 or delta.dim() != 2:
            continue
        if base.shape != delta.shape:
            continue
        out[name] = compute_rho_k(base, delta, rank_k, svd_dtype=svd_dtype)
    return out


# ---------------------------------------------------------------------------
# State-dict-level application
# ---------------------------------------------------------------------------


def _matches_target(name: str, targets: Tuple[str, ...]) -> bool:
    return any(t in name for t in targets)


def apply_oplora_to_state_dict(
    base_state_dict: Dict[str, torch.Tensor],
    lora_delta_state_dict: Dict[str, torch.Tensor],
    oplora_config: OPLoRAConfig,
) -> Tuple[Dict[str, torch.Tensor], OPLoRAStats]:
    """Apply OPLoRA projection layerwise.

    For each tensor in ``lora_delta_state_dict`` whose name contains any
    of ``oplora_config.target_modules``, look up the corresponding
    base-weight tensor in ``base_state_dict``, compute its orthogonal
    projectors at rank ``oplora_config.rank_k``, and project the delta.
    Tensors that don't match a target substring are passed through
    unchanged. Tensors that match a target but have no corresponding
    base weight are passed through unchanged with a placeholder rank
    of -1 in the stats (callers can detect this).

    Parameters
    ----------
    base_state_dict:
        Frozen base model weights.
    lora_delta_state_dict:
        The LoRA-induced update, keyed by the same names as
        ``base_state_dict`` (matched layers).
    oplora_config:
        Rank, target-module substrings, and SVD precision.

    Returns
    -------
    projected_delta_state_dict:
        Same keys as ``lora_delta_state_dict``; matched tensors are
        projected, unmatched tensors are returned by reference.
    stats:
        Per-layer telemetry (``OPLoRAStats``).
    """
    targets = tuple(oplora_config.target_modules)
    rank_k = oplora_config.rank_k
    svd_dtype = oplora_config.svd_dtype

    projected: Dict[str, torch.Tensor] = {}
    stats = OPLoRAStats()

    for name, delta in lora_delta_state_dict.items():
        is_target = _matches_target(name, targets)
        if not is_target:
            # Pass through unchanged.
            projected[name] = delta
            continue
        if name not in base_state_dict:
            # Target name pattern matched but we have no base weight to
            # build projectors from. Pass through with a marker.
            projected[name] = delta
            stats.rank_k_used[name] = -1
            stats.pre_projection_frobenius[name] = float(
                delta.detach().to(torch.float64).pow(2).sum().sqrt().item()
            )
            stats.post_projection_frobenius[name] = stats.pre_projection_frobenius[name]
            stats.top_k_singular_share[name] = 0.0
            continue

        base = base_state_dict[name]
        if base.dim() != 2 or delta.dim() != 2 or base.shape != delta.shape:
            # Non-2D or shape mismatch: pass through.
            projected[name] = delta
            continue

        m, n = base.shape
        rank_k_used = _resolve_rank_k(rank_k, m, n)

        # Factorized OPLoRA projection: never allocates dense (m,m)/(n,n) projectors.
        pre_norm = float(
            delta.detach().to(torch.float64).pow(2).sum().sqrt().item()
        )
        if rank_k_used == 0:
            proj = delta.clone()
            top_share = 0.0
        else:
            U_k, V_k, S = compute_orthogonal_basis(base, rank_k_used, svd_dtype=svd_dtype)
            proj = project_lora_update_factorized(delta, U_k, V_k)
            # Total squared Frobenius mass of W for exact singular share even under lowrank SVD.
            w_frob_sq = float(base.detach().to(torch.float64).pow(2).sum().item())
            head_sq = float(S[:rank_k_used].to(torch.float64).pow(2).sum().item())
            top_share = (head_sq / w_frob_sq) if w_frob_sq > 0.0 else 0.0
        post_norm = float(
            proj.detach().to(torch.float64).pow(2).sum().sqrt().item()
        )

        projected[name] = proj
        stats.rank_k_used[name] = rank_k_used
        stats.pre_projection_frobenius[name] = pre_norm
        stats.post_projection_frobenius[name] = post_norm
        stats.top_k_singular_share[name] = float(top_share)

        if oplora_config.apply_to_all_matched is False:
            # Already inside the matched-key branch; this flag is a no-op
            # in this implementation. Documented for future extension
            # (e.g., projecting EVERY matched base-weight tensor even
            # if it has no LoRA delta entry).
            pass

    return projected, stats
