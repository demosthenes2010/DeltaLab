"""Random control generators for the policy sweep harness.

Three full-checkpoint control types isolate the contribution of delta
*direction* vs *magnitude*:

1. **tensorwise_policy_random**: Generates a random Gaussian delta with
   per-tensor raw norms matching the real donor, then passes it through the
   same tensorwise budget policy (same multipliers, same beta). This tests
   whether the *direction* of the real delta matters beyond what the budget
   policy's *magnitude shaping* alone provides.

2. **per_tensor_norm_matched_random**: Generates a random unit-direction
   delta scaled to exactly match the real candidate's *post-budget applied
   norms* per tensor. This is the tightest possible control -- same
   per-tensor energy, purely random direction. No budget is applied because
   the norms are already matched to the output.

3. **global_drift_matched_random**: Generates a random perturbation with the
   same GLOBAL actual drift as the real candidate, but WITHOUT any policy
   shaping. All tensors are scaled by a single uniform factor so the total
   Frobenius norm of the delta matches the real candidate's drift_abs. This
   tests whether ANY random perturbation of the same total magnitude can
   recover D+.

The three above generators write a full safetensors checkpoint (base + delta,
cast to BF16 the same way streaming_materialize does) so the eval harness can
load them identically to real candidates.

In addition, a state-dict-native helper for adapter-training experiments
(T7 Memory Forge, T4 Training Chronometer, future LoRA-based actuators):

4. **generate_dare_random**: Produce a DARE-style random adapter at
   total-Frobenius-matched magnitude vs a real adapter delta. Operates on
   state-dict tensors (no HF checkpoint side-effects) so it composes with
   in-memory PD-Tune/LoRA adapter pipelines. Per DW-A, naive
   gaussian-then-DARE blows the Frobenius up by 1/sqrt(1-p); we *explicitly*
   rescale post-DARE to match the target's total Frobenius. The result has
   the same statistical structure as a DARE-applied real adapter (same
   drop pattern, sparse + rescaled magnitude) but no signal -- a matched-
   magnitude random control.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch

from .budgets import get_tensor_budget_multiplier
from .dare import apply_dare_to_state_dict
from .hf_io import SafetensorsReader, load_weight_map, resolve_model_path
from .materializer import _copy_model_metadata, _write_candidate_shards
from .schemas import CandidateManifest, CandidateRecipe

logger = logging.getLogger(__name__)


def _generate_random_direction(shape: List[int], seed: int) -> torch.Tensor:
    """Generate a unit-norm random Gaussian tensor of the given shape.

    Uses a per-tensor seed derived from the global seed + a shape-dependent
    hash so that different tensors get independent draws even with the same
    global seed.

    Optimisation: for tensors larger than 32M elements (e.g. embed_tokens,
    lm_head), CPU torch.randn with a Generator is ~50M elem/s single-threaded
    -- hitting 10+ seconds per call on a 525M-element tensor. When CUDA is
    available, generate on GPU (>1B elem/s) and copy back. Returns CPU
    tensor either way so callers don't need to know.
    """
    n = 1
    for s in shape:
        n *= s
    use_gpu = n >= 32_000_000 and torch.cuda.is_available()

    if use_gpu:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        t = torch.randn(
            shape, generator=gen, dtype=torch.float32, device="cuda",
        )
        norm = float(t.pow(2).sum().sqrt().item())
        if norm > 0:
            t = t / norm
        # Move back to CPU for the rest of the materialisation pipeline,
        # which expects CPU tensors. Free the GPU copy explicitly.
        t_cpu = t.cpu().contiguous()
        del t
        torch.cuda.empty_cache()
        return t_cpu

    gen = torch.Generator().manual_seed(seed)
    t = torch.randn(shape, generator=gen, dtype=torch.float32)
    norm = float(t.pow(2).sum().sqrt().item())
    if norm > 0:
        t = t / norm
    return t


def generate_tensorwise_policy_random(
    base_path: str,
    donor_fingerprint_tensors: Dict[str, float],
    recipe: CandidateRecipe,
    output_dir: str,
    base_global_norm: float,
    seed: int = 42,
) -> CandidateManifest:
    """Generate a random delta through the same tensorwise budget policy.

    For each tensor:
      1. Generate random Gaussian tensor of same shape as base
      2. Scale to match donor's raw delta norm for that tensor
      3. Apply the tensorwise budget (same multipliers, same beta)
      4. Add to base, cast to base dtype, and store

    Parameters
    ----------
    base_path : str
        Path to the base model checkpoint.
    donor_fingerprint_tensors : dict
        {tensor_name: raw_delta_norm} from the real donor fingerprint.
    recipe : CandidateRecipe
        Recipe carrying the policy's tensor_class_multipliers and beta_rel.
    output_dir : str
        Directory to write the random control checkpoint into.
    base_global_norm : float
        Global Frobenius norm of the base model weights.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    CandidateManifest
        Manifest for the random control with drift metrics filled.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_dir = resolve_model_path(base_path)
    weight_map = load_weight_map(base_dir)
    tensor_names = sorted(weight_map.keys())

    candidate_tensors: Dict[str, torch.Tensor] = {}
    per_tensor_drift: Dict[str, float] = {}
    drift_sq_sum = 0.0
    eps = 1e-10

    with SafetensorsReader(base_dir) as base_reader:
        for i, tname in enumerate(tensor_names):
            base_t = base_reader.get_tensor(tname)
            base_norm = float(base_t.float().pow(2).sum().double().sqrt().item())
            shape = list(base_t.shape)

            # Per-tensor seed: combine global seed with tensor index
            t_seed = seed + i * 7919  # prime offset for independence

            # Step 1: random direction
            rand_dir = _generate_random_direction(shape, t_seed)

            # Step 2: scale to match donor's raw delta norm
            donor_raw_norm = donor_fingerprint_tensors.get(tname, 0.0)
            raw_delta = rand_dir * donor_raw_norm

            # Step 3: apply tensorwise budget (same as materializer)
            raw_norm = donor_raw_norm  # by construction
            if recipe.beta_rel > 0 and base_norm > 0:
                gamma = get_tensor_budget_multiplier(
                    tname, recipe.tensor_class_multipliers or None
                )
                budget_t = gamma * recipe.beta_rel * base_norm
                if raw_norm > budget_t and budget_t > 0:
                    scale = budget_t / (raw_norm + eps)
                    raw_delta = raw_delta * scale
                    applied_norm = budget_t
                else:
                    applied_norm = raw_norm
            else:
                applied_norm = raw_norm

            # Step 4: add to base and cast to base dtype
            candidate_t = (base_t.float() + raw_delta).to(base_t.dtype).contiguous()
            # Measure actual BF16-quantized drift
            actual_drift = float(
                (candidate_t.float() - base_t.float()).pow(2).sum().sqrt().item()
            )
            per_tensor_drift[tname] = actual_drift
            drift_sq_sum += actual_drift ** 2

            candidate_tensors[tname] = candidate_t

    # Write checkpoint
    _write_candidate_shards(candidate_tensors, out, shard_max_bytes=5 * 1024**3)
    _copy_model_metadata(str(base_dir), out)

    drift_abs = math.sqrt(drift_sq_sum)
    top_drift = sorted(per_tensor_drift.items(), key=lambda kv: kv[1], reverse=True)[:20]

    manifest = CandidateManifest(
        candidate_id=recipe.candidate_id,
        recipe=recipe,
        output_path=str(out),
        materialized=True,
        drift_abs=drift_abs,
        drift_rel_base=drift_abs / (base_global_norm + eps),
        per_tensor_drift=per_tensor_drift,
        top_drift_tensors=top_drift,
    )

    # Write manifest
    manifest_path = out / "candidate_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, default=str)
    os.replace(tmp, manifest_path)

    return manifest


def generate_per_tensor_norm_matched_random(
    base_path: str,
    real_per_tensor_drift: Dict[str, float],
    output_dir: str,
    candidate_id: str,
    base_global_norm: float,
    seed: int = 42,
) -> CandidateManifest:
    """Generate a random direction matching the real candidate's per-tensor applied norms.

    For each tensor:
      1. Read real_applied_norm from real_per_tensor_drift
      2. Generate random unit vector of same shape as base tensor
      3. Scale to real_applied_norm
      4. Add to base, cast to base dtype, and store

    No budget is applied -- the norms are already matched to the post-budget output.

    Parameters
    ----------
    base_path : str
        Path to the base model checkpoint.
    real_per_tensor_drift : dict
        {tensor_name: applied_norm} from the real candidate's manifest.
    output_dir : str
        Directory to write the control checkpoint into.
    candidate_id : str
        Identifier for this control candidate.
    base_global_norm : float
        Global Frobenius norm of the base model weights.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    CandidateManifest
        Manifest with drift metrics filled.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_dir = resolve_model_path(base_path)
    weight_map = load_weight_map(base_dir)
    tensor_names = sorted(weight_map.keys())

    candidate_tensors: Dict[str, torch.Tensor] = {}
    per_tensor_drift: Dict[str, float] = {}
    drift_sq_sum = 0.0
    eps = 1e-10

    # Build a dummy recipe for the manifest
    dummy_recipe = CandidateRecipe(
        candidate_id=candidate_id,
        method=recipe_method_for_control(),
        donor_ids=[],
        alphas=[],
        is_matched_drift_control=True,
    )

    with SafetensorsReader(base_dir) as base_reader:
        for i, tname in enumerate(tensor_names):
            base_t = base_reader.get_tensor(tname)
            shape = list(base_t.shape)

            target_norm = real_per_tensor_drift.get(tname, 0.0)

            # Per-tensor seed
            t_seed = seed + i * 7919

            if target_norm > 0:
                rand_dir = _generate_random_direction(shape, t_seed)
                delta = rand_dir * target_norm
            else:
                delta = torch.zeros(shape, dtype=torch.float32)

            # Add to base and cast
            candidate_t = (base_t.float() + delta).to(base_t.dtype).contiguous()
            actual_drift = float(
                (candidate_t.float() - base_t.float()).pow(2).sum().sqrt().item()
            )
            per_tensor_drift[tname] = actual_drift
            drift_sq_sum += actual_drift ** 2

            candidate_tensors[tname] = candidate_t

    # Write checkpoint
    _write_candidate_shards(candidate_tensors, out, shard_max_bytes=5 * 1024**3)
    _copy_model_metadata(str(base_dir), out)

    drift_abs = math.sqrt(drift_sq_sum)
    top_drift = sorted(per_tensor_drift.items(), key=lambda kv: kv[1], reverse=True)[:20]

    manifest = CandidateManifest(
        candidate_id=candidate_id,
        recipe=dummy_recipe,
        output_path=str(out),
        materialized=True,
        drift_abs=drift_abs,
        drift_rel_base=drift_abs / (base_global_norm + eps),
        per_tensor_drift=per_tensor_drift,
        top_drift_tensors=top_drift,
    )

    manifest_path = out / "candidate_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, default=str)
    os.replace(tmp, manifest_path)

    return manifest


def generate_global_drift_matched_random(
    base_path: str,
    target_global_drift: float,
    output_dir: str,
    candidate_id: str,
    base_global_norm: float,
    seed: int = 42,
) -> CandidateManifest:
    """Generate a random perturbation matching the real candidate's global drift.

    Unlike per_tensor_norm_matched which preserves per-tensor energy distribution,
    this generator applies a single uniform scale so only the TOTAL Frobenius
    norm of the delta matches the real candidate.  This tests whether any random
    perturbation of the same overall magnitude can recover D+.

    Two-pass algorithm:
      Pass 1 -- generate unit-norm random directions for every tensor and
                accumulate their squared norms.
      Compute -- uniform scale = target_global_drift / total_random_norm.
      Pass 2 -- read base tensors, add scaled random directions, cast to base
                dtype, measure actual (BF16-quantised) drift.

    Parameters
    ----------
    base_path : str
        Path to the base model checkpoint.
    target_global_drift : float
        Target global Frobenius norm for the delta (typically the real
        candidate's ``drift_abs``).
    output_dir : str
        Directory to write the control checkpoint into.
    candidate_id : str
        Identifier for this control candidate.
    base_global_norm : float
        Global Frobenius norm of the base model weights.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    CandidateManifest
        Manifest with drift metrics filled.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_dir = resolve_model_path(base_path)
    weight_map = load_weight_map(base_dir)
    tensor_names = sorted(weight_map.keys())

    eps = 1e-10

    # ------------------------------------------------------------------
    # Pass 1: generate unit-norm random directions, accumulate total norm
    # ------------------------------------------------------------------
    rand_dirs: Dict[str, torch.Tensor] = {}
    sum_sq = 0.0

    with SafetensorsReader(base_dir) as base_reader:
        for i, tname in enumerate(tensor_names):
            shape = list(base_reader.get_tensor(tname).shape)
            t_seed = seed + i * 7919  # prime offset for independence
            rd = _generate_random_direction(shape, t_seed)
            rand_dirs[tname] = rd
            # rd is unit-norm by construction, but compute explicitly
            sum_sq += float(rd.pow(2).sum().item())

    total_random_norm = math.sqrt(sum_sq)
    scale = target_global_drift / (total_random_norm + eps)

    # ------------------------------------------------------------------
    # Pass 2: apply scaled deltas, write checkpoint
    # ------------------------------------------------------------------
    candidate_tensors: Dict[str, torch.Tensor] = {}
    per_tensor_drift: Dict[str, float] = {}
    drift_sq_sum = 0.0

    # Build a dummy recipe for the manifest
    dummy_recipe = CandidateRecipe(
        candidate_id=candidate_id,
        method=recipe_method_for_control(),
        donor_ids=[],
        alphas=[],
        is_matched_drift_control=True,
    )

    with SafetensorsReader(base_dir) as base_reader:
        for tname in tensor_names:
            base_t = base_reader.get_tensor(tname)
            delta = rand_dirs[tname] * scale

            # Add to base and cast to base dtype
            candidate_t = (base_t.float() + delta).to(base_t.dtype).contiguous()

            # Measure actual BF16-quantised drift
            actual_drift = float(
                (candidate_t.float() - base_t.float()).pow(2).sum().sqrt().item()
            )
            per_tensor_drift[tname] = actual_drift
            drift_sq_sum += actual_drift ** 2

            candidate_tensors[tname] = candidate_t

    # Write checkpoint
    _write_candidate_shards(candidate_tensors, out, shard_max_bytes=5 * 1024**3)
    _copy_model_metadata(str(base_dir), out)

    drift_abs = math.sqrt(drift_sq_sum)
    top_drift = sorted(per_tensor_drift.items(), key=lambda kv: kv[1], reverse=True)[:20]

    manifest = CandidateManifest(
        candidate_id=candidate_id,
        recipe=dummy_recipe,
        output_path=str(out),
        materialized=True,
        drift_abs=drift_abs,
        drift_rel_base=drift_abs / (base_global_norm + eps),
        per_tensor_drift=per_tensor_drift,
        top_drift_tensors=top_drift,
    )

    manifest_path = out / "candidate_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, default=str)
    os.replace(tmp, manifest_path)

    return manifest


def recipe_method_for_control():
    """Return the MergeMethod used for norm-matched random controls."""
    from .schemas import MergeMethod
    return MergeMethod.LINEAR


def extract_donor_tensor_norms(fingerprint_path: str) -> Dict[str, float]:
    """Load per-tensor raw delta norms from a donor fingerprint JSON file.

    Returns {tensor_name: delta_norm} dict.
    """
    with open(fingerprint_path, "r", encoding="utf-8") as f:
        fp_data = json.load(f)
    norms: Dict[str, float] = {}
    for tm in fp_data.get("tensor_metrics", []):
        norms[tm["tensor_name"]] = tm.get("delta_norm", 0.0)
    return norms


def generate_donor_blend_random(
    base_path: str,
    donor_path: str,
    donor_blend: float,
    recipe: CandidateRecipe,
    output_dir: str,
    base_global_norm: float,
    seed: int = 42,
    *,
    preserve_donor_norm: bool = True,
) -> CandidateManifest:
    """Mix the real donor delta with random noise at fixed magnitude.

    Per-tensor recipe (in fp32):
      1. donor_delta = donor_t - base_t           (real signal)
      2. donor_norm = ||donor_delta||             (per-tensor magnitude)
      3. random_dir = unit-norm Gaussian, same shape
      4. blended = donor_blend * donor_delta + (1 - donor_blend) * (random_dir * donor_norm)
      5. If preserve_donor_norm: blended *= donor_norm / (||blended|| + eps)
      6. Apply same tensorwise drift budget as the recipe carries
         (gamma * beta_rel * base_norm), so the candidate goes through
         the IDENTICAL pipeline as a real candidate.
      7. candidate_t = (base_t + budgeted_delta).to(base_t.dtype)

    Boundary cases (with preserve_donor_norm=True):
      donor_blend = 1.0  ->  exactly the real donor delta
      donor_blend = 0.0  ->  per-tensor norm-matched random direction
                             (equivalent to generate_per_tensor_norm_matched_random
                              if the budget would NOT clip; but here the budget
                              still applies, so this matches what a real
                              candidate's budgeted output looks like with
                              random direction at donor magnitude)

    Why this isolates direction quality:
      - Magnitude is held constant at donor_norm per tensor (step 5).
      - Budget shaping is identical to the real candidate (step 6).
      - Only the *direction* of the delta varies as we sweep donor_blend.

    Parameters
    ----------
    base_path : str
        Base model checkpoint path / id.
    donor_path : str
        Donor model checkpoint path / id (used to compute the real delta).
    donor_blend : float
        Mixing coefficient in [0.0, 1.0]. 1.0 = pure donor signal, 0.0 = pure
        random direction.
    recipe : CandidateRecipe
        Recipe carrying tensor_class_multipliers and beta_rel for the budget.
        The candidate_id from this recipe is used for the manifest.
    output_dir : str
        Directory to write the candidate checkpoint into.
    base_global_norm : float
        Global Frobenius norm of the base model weights.
    seed : int
        Per-tensor RNG seed; combined with a prime offset per tensor index
        for independent draws.
    preserve_donor_norm : bool
        If True (default), renormalize the blend to the donor's per-tensor
        norm so magnitude is identical to the real donor delta. If False,
        the natural blend norm sqrt(a^2 + (1-a)^2)*donor_norm is kept,
        which is smaller than the donor norm for 0 < a < 1.

    Returns
    -------
    CandidateManifest
        Manifest with drift metrics filled. ``is_matched_drift_control`` is
        True on the recipe so downstream report code recognizes it as a
        control-style candidate (not a hypothesis recipe).
    """
    if not 0.0 <= donor_blend <= 1.0:
        raise ValueError(f"donor_blend must be in [0,1]; got {donor_blend}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_dir = resolve_model_path(base_path)
    donor_dir = resolve_model_path(donor_path)
    weight_map = load_weight_map(base_dir)
    tensor_names = sorted(weight_map.keys())

    candidate_tensors: Dict[str, torch.Tensor] = {}
    per_tensor_drift: Dict[str, float] = {}
    per_tensor_raw: Dict[str, float] = {}
    drift_sq_sum = 0.0
    eps = 1e-10

    # GPU acceleration: when CUDA is available, perform the per-tensor
    # blend math on GPU. The randn generator alone on CPU dominates the
    # per-tensor cost for big tensors (10+ seconds for embed_tokens at
    # 525M elements); the donor.float() casts and arithmetic add several
    # more seconds each. Moving the entire per-tensor pipeline to GPU
    # collapses both costs (~50x speedup on A100). We still write CPU
    # bf16 tensors at the end so the rest of the materialiser pipeline
    # is unchanged.
    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")

    with SafetensorsReader(base_dir) as base_reader, \
         SafetensorsReader(donor_dir) as donor_reader:
        for i, tname in enumerate(tensor_names):
            base_t = base_reader.get_tensor(tname)
            shape = list(base_t.shape)

            # Step 1: read donor and validate
            try:
                donor_t = donor_reader.get_tensor(tname)
            except KeyError:
                candidate_tensors[tname] = base_t.clone().contiguous()
                per_tensor_drift[tname] = 0.0
                per_tensor_raw[tname] = 0.0
                continue

            if donor_t.shape != base_t.shape:
                logger.warning(
                    "shape mismatch %s base=%s donor=%s -> zero delta",
                    tname, base_t.shape, donor_t.shape,
                )
                candidate_tensors[tname] = base_t.clone().contiguous()
                per_tensor_drift[tname] = 0.0
                per_tensor_raw[tname] = 0.0
                continue

            # Step 2: move to compute device, cast to fp32 once
            base_fp32 = base_t.to(device=device, dtype=torch.float32)
            donor_fp32 = donor_t.to(device=device, dtype=torch.float32)

            # Step 3: per-tensor working values (single float32 path, no
            # repeat casts of the same source tensor)
            base_norm = float(base_fp32.pow(2).sum().double().sqrt().item())
            donor_delta = donor_fp32 - base_fp32
            del donor_fp32
            donor_norm = float(donor_delta.pow(2).sum().double().sqrt().item())

            if donor_norm <= eps:
                candidate_tensors[tname] = base_t.clone().contiguous()
                per_tensor_drift[tname] = 0.0
                per_tensor_raw[tname] = 0.0
                del base_fp32, donor_delta
                continue

            # Step 4: random unit direction (on the same device)
            t_seed = seed + i * 7919
            if cuda_ok:
                gen = torch.Generator(device="cuda").manual_seed(t_seed)
                rand_dir = torch.randn(
                    shape, generator=gen, dtype=torch.float32, device=device,
                )
            else:
                gen = torch.Generator().manual_seed(t_seed)
                rand_dir = torch.randn(
                    shape, generator=gen, dtype=torch.float32,
                )
            rand_norm = float(rand_dir.pow(2).sum().double().sqrt().item())
            if rand_norm > 0:
                rand_dir = rand_dir / rand_norm
            # Scale to donor magnitude in-place (fewer allocations)
            rand_dir.mul_(donor_norm)

            # Step 5: blend (in-place on rand_dir to avoid extra allocation)
            # blended = a*donor_delta + (1-a)*random_scaled
            blended = rand_dir
            blended.mul_(1.0 - donor_blend)
            blended.add_(donor_delta, alpha=donor_blend)
            del donor_delta

            # Step 6: optional renormalisation to donor magnitude
            if preserve_donor_norm:
                blended_norm = float(
                    blended.pow(2).sum().double().sqrt().item()
                )
                if blended_norm > eps:
                    blended.mul_(donor_norm / blended_norm)

            raw_norm_t = float(blended.pow(2).sum().double().sqrt().item())
            per_tensor_raw[tname] = raw_norm_t

            # Step 7: tensorwise budget (matches real candidate pipeline)
            applied_norm_t = raw_norm_t
            if recipe.beta_rel > 0 and base_norm > 0:
                gamma = get_tensor_budget_multiplier(
                    tname, recipe.tensor_class_multipliers or None,
                )
                budget_t = gamma * recipe.beta_rel * base_norm
                if raw_norm_t > budget_t and budget_t > 0:
                    blended.mul_(budget_t / (raw_norm_t + eps))
                    applied_norm_t = budget_t

            # Step 8: build candidate, cast to bf16, copy back to CPU
            candidate_fp32 = base_fp32 + blended
            del base_fp32, blended
            candidate_t = candidate_fp32.to(base_t.dtype)
            del candidate_fp32

            # actual_drift in bf16: we need this for the manifest's
            # per_tensor_drift dict. Compute on GPU then ship the scalar.
            base_back_fp32 = base_t.to(device=device, dtype=torch.float32)
            actual_drift = float(
                (candidate_t.float() - base_back_fp32)
                .pow(2).sum().double().sqrt().item()
            )
            del base_back_fp32

            per_tensor_drift[tname] = actual_drift
            drift_sq_sum += actual_drift ** 2
            candidate_tensors[tname] = candidate_t.cpu().contiguous()
            del candidate_t

        if cuda_ok:
            torch.cuda.empty_cache()

    # Write checkpoint
    _write_candidate_shards(candidate_tensors, out, shard_max_bytes=5 * 1024**3)
    _copy_model_metadata(str(base_dir), out)

    drift_abs = math.sqrt(drift_sq_sum)
    top_drift = sorted(per_tensor_drift.items(), key=lambda kv: kv[1], reverse=True)[:20]

    # Mark as control so downstream tools route it correctly. We keep the
    # real recipe (carrying multipliers + beta_rel) so the report can
    # show the budget that was actually applied.
    recipe_for_manifest = recipe.model_copy(update={
        "is_matched_drift_control": True,
        "matched_to": f"donor_blend_a{donor_blend:.2f}",
    })

    manifest = CandidateManifest(
        candidate_id=recipe.candidate_id,
        recipe=recipe_for_manifest,
        output_path=str(out),
        materialized=True,
        drift_abs=drift_abs,
        drift_rel_base=drift_abs / (base_global_norm + eps),
        per_tensor_drift=per_tensor_drift,
        top_drift_tensors=top_drift,
    )

    manifest_path = out / "candidate_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, default=str)
    os.replace(tmp, manifest_path)

    return manifest


# ---------------------------------------------------------------------------
# State-dict-native DARE random control (T7 Memory Forge / T4 chronometer / etc.)
# ---------------------------------------------------------------------------


def _state_dict_total_frobenius(
    sd: Dict[str, torch.Tensor],
    parameter_filter_fn: Optional[Callable[[str], bool]] = None,
) -> float:
    """Total Frobenius norm sqrt(sum_t ||t||_F^2) over the float tensors.

    Skips non-floating-point tensors (e.g. integer buffers) and any tensors
    rejected by ``parameter_filter_fn``. Computes per-tensor norms in
    float32 and accumulates in float64 for numerical robustness.
    """
    sum_sq = 0.0
    for name, t in sd.items():
        if not torch.is_floating_point(t):
            continue
        if parameter_filter_fn is not None and not parameter_filter_fn(name):
            continue
        sum_sq += float(t.detach().to(torch.float32).pow(2).sum().double().item())
    return math.sqrt(sum_sq)


def generate_dare_random(
    target_state_dict: Dict[str, torch.Tensor],
    *,
    drop_rate: float = 0.9,
    seed: int = 42,
    parameter_filter_fn: Optional[Callable[[str], bool]] = None,
) -> Dict[str, torch.Tensor]:
    """Generate a DARE-style random adapter at total-Frobenius-matched magnitude.

    Per DW-A: DARE preserves elementwise expectation, NOT Frobenius. Applying
    DARE drop-and-rescale to a gaussian random tensor at drop_rate=p gives
    a Frobenius ratio of approximately ``1/sqrt(1-p)`` (the rescale-by-
    ``1/(1-p)`` on a keep_rate-fraction of unit-variance entries). At p=0.9
    that is ``sqrt(10) ~ 3.16x`` the pre-DARE gaussian Frobenius -- which
    is itself drawn at unit variance per element, NOT magnitude-matched to
    the target. To produce a CONTROL at the same TOTAL Frobenius as
    ``target_state_dict``:

      1. Generate gaussian random tensors of matching shape/dtype.
      2. Apply DARE drop-and-rescale at ``drop_rate`` (skips non-float
         tensors and any tensors rejected by ``parameter_filter_fn``).
      3. Rescale globally to match the target's total Frobenius norm
         (correcting for BOTH the unit-variance gaussian baseline AND the
         ``1/sqrt(1-p)`` blowup; both are absorbed into one scalar).

    The result has the same statistical structure as a DARE-applied real
    adapter (sparsity pattern set by drop_rate, rescaled magnitude) but no
    signal -- useful as a matched-magnitude random control for adapter-vs-
    control comparisons in T7 / T4 brackets.

    Tensor-set semantics:
      - Float tensors that pass ``parameter_filter_fn`` (or all of them when
        ``parameter_filter_fn is None``) are subject to DARE + rescale.
      - All OTHER tensors (integer buffers; filtered-out parameters) are
        carried through *as identity copies of the target* so the output
        ``state_dict`` is shape-identical to the input. The 1% Frobenius-
        match contract holds on the *active* parameter subset, which is
        the comparison the control was designed for.

    Parameters
    ----------
    target_state_dict : Dict[str, torch.Tensor]
        The real adapter delta to match. Tensor names + shapes are mirrored
        in the output. Only the SHAPES (and the per-tensor Frobenius
        accounting that derives the global match scale) of the input are
        used -- the input values are NOT used as the random draw seed (we
        generate fresh gaussian noise; that is what makes this a *random*
        control rather than e.g. a permutation control).
    drop_rate : float, default 0.9
        DARE drop probability in [0, 1). Same default as the DARE paper's
        strong baseline.
    seed : int, default 42
        Master seed for both gaussian generation and DARE bernoulli mask.
        Two distinct generator streams are derived (gaussian + DARE) so
        the streams are independent.
    parameter_filter_fn : Optional[Callable[[str], bool]], default None
        If provided, only tensors where ``parameter_filter_fn(name)``
        returns True are subject to DARE + rescale. Other tensors
        (including integer buffers and rejected floats) pass through
        identity-copied. Default: all float tensors are processed.

    Returns
    -------
    Dict[str, torch.Tensor]
        New state_dict with same keys + shapes as ``target_state_dict``;
        active (float, filter-admitted) tensors are DARE-style random;
        passive tensors are identity-copied. Total Frobenius over the
        active subset matches the target's total Frobenius over the same
        subset within 1% (test contract).

    Raises
    ------
    ValueError
        If ``drop_rate`` is outside [0, 1) (forwarded from
        ``apply_dare_to_state_dict``).
    """
    # 1. Compute target total Frobenius over the active subset (filter +
    #    floating-point only). This is the magnitude we will match.
    target_total_fro = _state_dict_total_frobenius(
        target_state_dict, parameter_filter_fn=parameter_filter_fn,
    )

    # 2. Generate gaussian random tensors of matching shape + dtype on the
    #    same device as the target. Non-float tensors are identity-copied.
    #    Filtered-out floats are also identity-copied. We use a dedicated
    #    generator for gaussian draws so seed bookkeeping stays clean.
    gauss_gen_seed = int(seed)
    dare_gen_seed = int(seed) + 1

    random_state_dict: Dict[str, torch.Tensor] = {}
    for name, t in target_state_dict.items():
        if not torch.is_floating_point(t):
            # Non-float tensors (e.g. integer buffers) carry through as a copy.
            random_state_dict[name] = t.detach().clone()
            continue
        if parameter_filter_fn is not None and not parameter_filter_fn(name):
            random_state_dict[name] = t.detach().clone()
            continue

        # Generate gaussian noise of matching shape on the right device.
        # Use a per-tensor sub-seed derived from the master seed + a hash
        # of the parameter name so that distinct names get independent
        # random draws even at the same master seed. Name-based hashing
        # keeps the result invariant to dict iteration order.
        sub_seed = (gauss_gen_seed + (hash(name) & 0x7FFFFFFF)) & 0x7FFFFFFF
        if t.is_cuda:
            gen = torch.Generator(device=t.device).manual_seed(sub_seed)
            rand_t = torch.randn(
                t.shape, generator=gen, dtype=torch.float32, device=t.device,
            )
        else:
            gen = torch.Generator().manual_seed(sub_seed)
            rand_t = torch.randn(t.shape, generator=gen, dtype=torch.float32)
        # Cast to target dtype so DARE preserves dtype on output.
        random_state_dict[name] = rand_t.to(t.dtype)

    # 3. Apply DARE drop-and-rescale to the active subset. We forward the
    #    parameter_filter_fn so DARE itself respects it (defensive: even
    #    though we already filtered above, this keeps the DARE stats
    #    consistent if the helper is ever extended to log them). A single
    #    shared generator is used so bernoulli draws are reproducible at
    #    the master seed.
    dare_gen = torch.Generator().manual_seed(dare_gen_seed)
    dared_state_dict, _stats = apply_dare_to_state_dict(
        random_state_dict,
        drop_rate=drop_rate,
        generator=dare_gen,
        parameter_filter_fn=parameter_filter_fn,
    )

    # 4. Compute the post-DARE total Frobenius over the active subset and
    #    derive the global rescale factor. This explicitly corrects for
    #    BOTH the unit-variance gaussian baseline AND the 1/sqrt(1-p)
    #    DARE blowup; both are absorbed into one scalar. If the post-DARE
    #    total is zero (degenerate: empty active subset, or target subset
    #    entirely integer/filtered-out), no rescale is applied -- the
    #    identity-copied state-dict is the only sensible "control" for
    #    an empty target.
    eps = 1e-12
    post_dare_total_fro = _state_dict_total_frobenius(
        dared_state_dict, parameter_filter_fn=parameter_filter_fn,
    )
    if post_dare_total_fro > eps and target_total_fro > 0.0:
        scale = target_total_fro / post_dare_total_fro
        for name, t in dared_state_dict.items():
            if not torch.is_floating_point(t):
                continue
            if (
                parameter_filter_fn is not None
                and not parameter_filter_fn(name)
            ):
                continue
            dared_state_dict[name] = (t.to(torch.float32) * scale).to(t.dtype)

    return dared_state_dict
