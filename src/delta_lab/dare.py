"""DARE drop-and-rescale operator (Yu et al., ICML 2024).

DARE (Drop And REscale) is a simple sparsity operator:

    M_j ~ Bernoulli(1 - p)
    Delta'_j = (M_j * Delta_j) / (1 - p)

In words: zero out a fraction p of the delta's parameters at random,
then rescale the survivors by 1/(1-p) to preserve the expected
contribution. Empirically effective with p as high as 0.9.

In the Delta Lab framework, DARE is the **random control** for
sparsity-based compression. The Delta Distiller's top-k tensor
selection is a structured non-random version of the same general
operation. Running DARE alongside top-k% gives us another
matched-random control class beyond the existing three
(per-tensor norm-matched, tensorwise policy random, global drift
matched-random).

Reference:
    Yu, L. et al. "Language Models Are Super Mario: Absorbing
    Abilities from Homologous Models as a Free Lunch." ICML 2024.

Created 2026-05-04 as part of R12 literature integration (see
`docs/COMPETITIVE_LANDSCAPE.md` §2.4 and
`R12_literature_integration_plan_v1.md` §"DARE sparsity control").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch


def per_tensor_seed_from_name(seed_base: int, name: str) -> int:
    """Deterministic 32-bit per-tensor seed from a candidate-level seed + name.

    Used by stochastic compression methods (DARE, future TSV-randomization,
    etc.) to derive a unique-per-tensor RNG seed that is **tensor-order
    independent**: re-running the materializer in any order yields
    byte-identical masks for the same ``(seed_base, name)`` pair.

    Why a custom rolling-hash mixer (vs. ``hash()`` or ``adler32``):
    - Python's built-in ``hash()`` is randomized per-process via
      ``PYTHONHASHSEED``, so it's unsafe for cross-run reproducibility.
    - ``zlib.adler32`` is deterministic but pulls in a stdlib import in
      a hot inner loop (called per tensor per candidate).
    - The 31-multiplier rolling hash here is the same primitive Java's
      ``String.hashCode()`` uses; it's deterministic, importless,
      and well-distributed for the alphanumeric-with-dots tensor names
      in HF state dicts.

    Parameters
    ----------
    seed_base : int
        Candidate-level seed (e.g. 42 by project convention; YAML's
        ``distiller_eval.random_seed`` overrides at the matrix level).
        Truncated to 32 bits.
    name : str
        Per-tensor name, typically a HF state-dict key like
        ``"model.layers.7.self_attn.q_proj.weight"``.

    Returns
    -------
    int
        A 32-bit value suitable for ``torch.Generator.manual_seed()``.
    """
    h = seed_base & 0xFFFFFFFF
    for c in name:
        h = ((h * 31) + ord(c)) & 0xFFFFFFFF
    return h


@dataclass
class DAREStats:
    """Per-tensor stats from a DARE application, for diagnostic logging."""
    tensor_name: str
    n_params_total: int
    n_params_kept: int
    drop_rate_target: float
    drop_rate_actual: float
    pre_drop_frobenius: float
    post_drop_frobenius: float
    post_drop_rescaled_frobenius: float


def apply_dare_to_tensor(
    delta: torch.Tensor,
    drop_rate: float,
    *,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, DAREStats]:
    """Apply DARE drop-and-rescale to a single delta tensor.

    Parameters
    ----------
    delta : torch.Tensor
        The delta (donor - base) tensor to sparsify.
    drop_rate : float
        Probability of zeroing each parameter, in [0, 1). The DARE paper
        used 0.9 as a strong baseline; 0.5 is more conservative.
    generator : torch.Generator, optional
        Pre-seeded generator for reproducibility. If None, uses the
        default PyTorch RNG.

    Returns
    -------
    sparsified_delta : torch.Tensor
        The DARE-processed delta. Same shape as input. Zeroed where the
        Bernoulli sample was 0; rescaled by 1/(1-drop_rate) where it
        was 1.
    stats : DAREStats
        Per-tensor diagnostic stats.

    Raises
    ------
    ValueError if drop_rate is outside [0, 1).
    """
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError(
            f"drop_rate must be in [0, 1), got {drop_rate}"
        )

    pre_drop_frob = float(torch.norm(delta).item())
    keep_rate = 1.0 - drop_rate

    if drop_rate == 0.0:
        # No-op: keep everything, no rescale needed
        return delta.clone(), DAREStats(
            tensor_name="(unspecified)",
            n_params_total=delta.numel(),
            n_params_kept=delta.numel(),
            drop_rate_target=0.0,
            drop_rate_actual=0.0,
            pre_drop_frobenius=pre_drop_frob,
            post_drop_frobenius=pre_drop_frob,
            post_drop_rescaled_frobenius=pre_drop_frob,
        )

    # Bernoulli mask: 1 with probability keep_rate, 0 with probability drop_rate
    if generator is not None:
        mask = (
            torch.rand(delta.shape, generator=generator, device=delta.device)
            < keep_rate
        )
    else:
        mask = torch.rand(delta.shape, device=delta.device) < keep_rate
    mask = mask.to(delta.dtype)

    n_kept = int(mask.sum().item())
    drop_actual = 1.0 - (n_kept / delta.numel())

    # Apply the mask, then rescale survivors by 1/keep_rate
    dropped = delta * mask
    post_drop_frob = float(torch.norm(dropped).item())
    rescaled = dropped / keep_rate
    post_rescale_frob = float(torch.norm(rescaled).item())

    stats = DAREStats(
        tensor_name="(unspecified)",
        n_params_total=delta.numel(),
        n_params_kept=n_kept,
        drop_rate_target=drop_rate,
        drop_rate_actual=drop_actual,
        pre_drop_frobenius=pre_drop_frob,
        post_drop_frobenius=post_drop_frob,
        post_drop_rescaled_frobenius=post_rescale_frob,
    )

    return rescaled, stats


def apply_dare_to_state_dict(
    delta_state_dict: Dict[str, torch.Tensor],
    drop_rate: float,
    *,
    generator: Optional[torch.Generator] = None,
    parameter_filter_fn=None,
) -> tuple[Dict[str, torch.Tensor], Dict[str, DAREStats]]:
    """Apply DARE to all tensors in a delta state dict.

    Parameters
    ----------
    delta_state_dict : Dict[str, torch.Tensor]
        Map from parameter name to delta tensor.
    drop_rate : float
        Probability of zeroing each parameter.
    generator : torch.Generator, optional
        Pre-seeded generator for reproducibility across all tensors.
    parameter_filter_fn : callable(name) -> bool, optional
        If provided, only tensors where ``filter_fn(name)`` returns True
        get DARE applied. Other tensors pass through unchanged. Default:
        all tensors.

    Returns
    -------
    new_state_dict : Dict[str, torch.Tensor]
        Same keys as input; values are DARE-processed where the filter
        admitted, else identity.
    stats : Dict[str, DAREStats]
        Per-tensor stats (only for tensors where DARE was actually applied).
    """
    new_state = {}
    all_stats = {}
    for name, tensor in delta_state_dict.items():
        if parameter_filter_fn is not None and not parameter_filter_fn(name):
            new_state[name] = tensor
            continue
        if not torch.is_floating_point(tensor):
            # Skip non-float tensors (e.g. token-id buffers).
            new_state[name] = tensor
            continue
        new_tensor, stats = apply_dare_to_tensor(
            tensor, drop_rate, generator=generator
        )
        # Decorate stats with the actual tensor name
        stats.tensor_name = name
        new_state[name] = new_tensor
        all_stats[name] = stats
    return new_state, all_stats


def dare_summary(stats: Dict[str, DAREStats]) -> Dict[str, float]:
    """Aggregate per-tensor DAREStats into summary scalars for logging."""
    if not stats:
        return {
            "n_tensors": 0,
            "total_params": 0,
            "total_kept": 0,
            "mean_drop_rate_actual": 0.0,
            "total_pre_drop_frobenius": 0.0,
            "total_post_drop_frobenius": 0.0,
            "total_post_rescaled_frobenius": 0.0,
        }
    return {
        "n_tensors": len(stats),
        "total_params": sum(s.n_params_total for s in stats.values()),
        "total_kept": sum(s.n_params_kept for s in stats.values()),
        "mean_drop_rate_actual": sum(
            s.drop_rate_actual for s in stats.values()
        ) / len(stats),
        "total_pre_drop_frobenius": sum(
            s.pre_drop_frobenius**2 for s in stats.values()
        ) ** 0.5,
        "total_post_drop_frobenius": sum(
            s.post_drop_frobenius**2 for s in stats.values()
        ) ** 0.5,
        "total_post_rescaled_frobenius": sum(
            s.post_drop_rescaled_frobenius**2 for s in stats.values()
        ) ** 0.5,
    }
