"""P30X reusable MCQ option-position shuffle rail (V4 section 2.8 hard gate).

This lifts the inline EXT-05 option-position shuffle from
``scripts/p30_ext_full_gpu_runner.py`` (``render_prompt`` + the per-seed
``rng.shuffle(order)`` loop + ``summarize_ext05``) into a reusable,
model-free rail that any MCQ route / predictor / calibration / mechanism
cell can call.

Why this rail exists (canon, do not weaken)
--------------------------------------------
V4 section 2.8 ("MCQ option-position shuffle rule") and
``P30X_AUTONOMOUS_DECISION_RULES.md`` section 7 make option-shuffle
robustness a HARD GATE on every MCQ cell that makes a route / predictor /
calibration / core-fringe / mechanism claim. If shuffling the option
positions moves the model's labels / predictions materially and the
claimed signal does not survive on the shuffled order, the cell may report
an *MCQ artifact* but CANNOT promote a model-mechanism or routing claim
(it drops to ``DIAGNOSTIC_ONLY`` / a measurement-interface law).

The tau rule (DECISION_RULES section 7, verbatim intent)
--------------------------------------------------------
``shuffle_robust_pass = prediction_change_rate <= tau AND the claimed
feature's AUC survives on the shuffled order``. Default ``tau = 0.10``,
but tau is ANCHOR-RELATIVE: at the first MCQ smoke, calibrate tau from the
L3-anchor shuffle baseline -- if L3's own ``pred_change_rate > 0.10``, set
``tau = L3_baseline + 0.10`` and record the value + date in the rules doc.
P30-EXT measured ``pred_change_rate = 0.700`` on Llama, so a raw 0.10 is
often unattainable; an anchor-relative threshold is what isolates a
genuine FAMILY BREAK from baseline MCQ option-order fragility.

What this module provides
-------------------------
``shuffle_options(mcq_item, seed) -> permuted_item``
    Deterministically permute the option positions of one MCQ item. Gold
    tracks by CONTENT (decoded option text / original key), never by
    position -- exactly the ``render_prompt`` ``expected_map`` contract:
    the original gold key maps to whatever position it lands in.

``summarize_shuffle(orig_results, shuffled_results) -> dict``
    Compute ``label_change_rate``, ``prediction_change_rate``,
    ``mean_margin_range`` and apply the CONTROLLED_VOCAB tau rule to set
    ``shuffle_robust_pass``. Mirrors ``summarize_ext05`` but is decoupled
    from the GPU runner: it consumes already-scored per-(prompt, seed)
    result rows from any scorer.

``build_option_shuffle_manifest(...) -> dict``
    Emit the exact ``option_shuffle_manifest.json`` shape required by
    V4 section 2.8 (``original_choice_order``, ``shuffled_choice_order_seed``,
    ``label_change_rate``, ``prediction_change_rate``, ``mean_margin_range``,
    ``shuffle_stability_pass``).

Purity / discipline
--------------------
Model-free and side-effect-free. ``shuffle_options`` uses
``random.Random(seed)`` so a given (item, seed) is byte-reproducible and
matches the runner's per-prompt-seed determinism intent. No torch, no I/O.

Reused sources
--------------
- ``scripts/p30_ext_full_gpu_runner.py``: ``render_prompt`` (the
  ``expected_map`` content-tracking contract), the ``rng.shuffle(order)``
  per-perm-seed loop, and ``summarize_ext05`` (the change-rate /
  margin-range aggregation).
- ``runs/phase30x_cross_receptor_canon/P30X_AUTONOMOUS_DECISION_RULES.md``
  section 7 + ``source_inputs/..._RUNBOOK_V4.md`` section 2.8 (the tau
  rule + manifest shape).

# REGISTRATION NEEDED: this rail is intentionally NOT auto-registered.
# To wire it into a cell runner, import ``run_option_shuffle_rail`` (or
# ``shuffle_options`` + ``summarize_shuffle``) directly. Do NOT edit
# ``delta_lab/scorers/__init__.py`` or any dispatcher in this change;
# registration is a separate, reviewed step.
#   scoring_method / rail name to register: "p30x_option_shuffle"
"""
from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence

# Default option-shuffle robustness threshold (V4 section 2.8 /
# DECISION_RULES section 7). Anchor-relative: override via the
# ``tau`` argument once the L3-anchor baseline is measured.
DEFAULT_SHUFFLE_TAU = 0.10

# The letters used to label rendered option positions. Matches the
# runner's ``list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")`` convention.
_POSITION_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# ---------------------------------------------------------------------------
# Item-level option shuffle (gold tracks by content, not position)
# ---------------------------------------------------------------------------

def _option_keys(mcq_item: Dict[str, Any]) -> List[str]:
    """Resolve the ordered list of original option keys for an item.

    Supports both shapes used across the project:
      - ``options``: ``{letter: text}`` (EXT-05 runner shape), with an
        optional ``choices`` list giving the canonical order.
      - ``choices``: a list of original keys (EXT-05 ``rec["choices"]``).

    Returns the list of original keys in their *original* presentation
    order. Raises ``ValueError`` on a malformed / empty item so callers
    cannot silently shuffle nothing.
    """
    choices = mcq_item.get("choices")
    options = mcq_item.get("options")
    if choices:
        keys = list(choices)
    elif isinstance(options, dict) and options:
        keys = list(options.keys())
    else:
        raise ValueError(
            "mcq_item must provide non-empty 'choices' (list) or "
            "'options' (dict); got neither"
        )
    if not keys:
        raise ValueError("mcq_item has an empty option set")
    return keys


def shuffle_options(mcq_item: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Permute the option POSITIONS of one MCQ item; gold tracks by content.

    Parameters
    ----------
    mcq_item:
        A dict describing one MCQ. Recognised fields:
          ``options``  : ``{original_key: option_text}`` (preferred).
          ``choices``  : list of original keys (defines original order).
          ``expected`` : the original gold KEY (e.g. ``"C"``).
          ``question_stem`` / ``prompt_id`` : carried through verbatim.
    seed:
        Permutation seed. ``seed == 0`` is the canonical identity / original
        order (no shuffle), matching the runner's ``if seed:`` guard so the
        baseline perm is reproducible alongside the shuffled perms.

    Returns
    -------
    A NEW item dict (the input is not mutated) with:
      ``order``               : the permuted list of ORIGINAL keys.
      ``expected_map``        : ``{original_key: new_position_letter}`` --
                                identical contract to the runner's
                                ``render_prompt`` second return value.
      ``options_by_position`` : ``{new_position_letter: option_text}`` --
                                what the model actually sees.
      ``expected``            : the NEW position letter the gold content
                                now occupies (gold tracked by CONTENT).
      ``expected_original``   : the original gold key, carried through.
      ``perm_seed``           : the seed used.
      ``gold_text``           : the decoded gold option text (the invariant
                                that the shuffle must preserve), when option
                                text is available.

    Gold-by-content guarantee
    -------------------------
    The gold ANSWER is the option *content*, not the position letter. After
    a permutation, ``expected`` is recomputed as the new position letter for
    the original gold key, so a content-aware scorer always grades the same
    underlying option regardless of where it landed. This is precisely the
    ``expected = exp_map[rec["expected"]]`` line in the EXT-05 runner.
    """
    keys = _option_keys(mcq_item)
    order = list(keys)
    if seed:
        rng = random.Random(seed)
        rng.shuffle(order)

    if len(order) > len(_POSITION_LETTERS):
        raise ValueError(
            f"option set of size {len(order)} exceeds supported "
            f"{len(_POSITION_LETTERS)} position letters"
        )

    # expected_map: original key -> new position letter (render_prompt contract).
    expected_map = {old_key: _POSITION_LETTERS[i] for i, old_key in enumerate(order)}

    options = mcq_item.get("options")
    options_by_position: Dict[str, str] = {}
    gold_text: Optional[str] = None
    if isinstance(options, dict) and options:
        for i, old_key in enumerate(order):
            options_by_position[_POSITION_LETTERS[i]] = options.get(old_key)

    expected_original = mcq_item.get("expected")
    expected_new = expected_map.get(expected_original) if expected_original is not None else None
    if isinstance(options, dict) and expected_original in options:
        gold_text = options.get(expected_original)

    permuted = dict(mcq_item)  # carry question_stem / prompt_id / etc.
    permuted.update(
        {
            "order": order,
            "expected_map": expected_map,
            "options_by_position": options_by_position,
            "expected": expected_new,
            "expected_original": expected_original,
            "gold_text": gold_text,
            "perm_seed": seed,
        }
    )
    return permuted


def shuffle_seeds_for_item(
    mcq_item: Dict[str, Any],
    seeds: Sequence[int] = (0, 1, 2),
) -> List[Dict[str, Any]]:
    """Convenience: produce the permuted items for a set of perm-seeds.

    Mirrors the runner's ``for seed in [0, 1, 2]`` loop. ``seed == 0`` is
    the identity baseline; the rest are shuffled.
    """
    return [shuffle_options(mcq_item, seed) for seed in seeds]


# ---------------------------------------------------------------------------
# Aggregation (decoupled reimplementation of summarize_ext05)
# ---------------------------------------------------------------------------

def _resolve_baseline_seed(seeds: List[int]) -> Optional[int]:
    """The canonical baseline perm is seed 0 if present, else the min seed."""
    if not seeds:
        return None
    return 0 if 0 in seeds else min(seeds)


def _decode_predicted_content(row: Dict[str, Any]) -> Any:
    """Map a row's predicted position letter back to the original option key/content.

    Under option shuffling, ``predicted_choice`` is a *position* letter (e.g.
    ``"C"``) in the permuted prompt. Comparing raw position letters across
    permutations conflates content-consistent predictions with position flips.
    We recover the underlying option identity using (in order of preference):
      1. explicit ``predicted_choice_original`` / ``decoded_choice`` if present;
      2. ``expected_map`` (``{original_key: new_position_letter}``) inverted;
      3. ``order`` (permuted list of original keys by position index);
      4. ``options_by_position`` (maps position letter to option text);
      5. raw ``predicted_choice`` fallback when no permutation mapping is present.
    """
    for explicit in ("predicted_choice_original", "decoded_choice"):
        if row.get(explicit) is not None:
            return row.get(explicit)

    pred = row.get("predicted_choice")
    if pred is None:
        return None

    exp_map = row.get("expected_map")
    if isinstance(exp_map, dict) and exp_map:
        inv = {str(pos): orig for orig, pos in exp_map.items()}
        if str(pred) in inv:
            return inv[str(pred)]

    order = row.get("order")
    if isinstance(order, (list, tuple)) and order:
        inv_order = {
            _POSITION_LETTERS[i]: orig
            for i, orig in enumerate(order)
            if i < len(_POSITION_LETTERS)
        }
        if str(pred) in inv_order:
            return inv_order[str(pred)]

    opts_by_pos = row.get("options_by_position")
    if isinstance(opts_by_pos, dict) and pred in opts_by_pos:
        return opts_by_pos[pred]

    return pred


def summarize_shuffle(
    orig_results: Sequence[Dict[str, Any]],
    shuffled_results: Sequence[Dict[str, Any]],
    *,
    tau: float = DEFAULT_SHUFFLE_TAU,
    feature_auc_survives: Optional[bool] = None,
    l3_anchor_pred_change_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregate shuffle robustness over scored per-(prompt, seed) rows.

    Parameters
    ----------
    orig_results, shuffled_results:
        Per-(prompt_id, perm_seed) scored rows. The two arguments are
        concatenated, so callers may pass the baseline rows in
        ``orig_results`` and the shuffled rows in ``shuffled_results``, or
        pass everything in either and leave the other empty. Each row must
        carry:
          ``prompt_id``        : str
          ``perm_seed``        : int (0 = baseline; >0 = shuffled)
          ``predicted_choice`` : the model's chosen POSITION letter
          ``top_margin``       : float (top-1 vs top-2 logprob gap)
        Optional (enables ``label_change_rate``):
          ``model_id``         : str ("base" vs candidate)
          ``label``            : a precomputed per-row label, OR
          ``base_score`` + ``candidate_score`` to derive one (rare).
    tau:
        The robustness threshold. Default 0.10; pass an anchor-relative
        value when L3's baseline exceeds 0.10.
    feature_auc_survives:
        Whether the cell's claimed feature AUC survives on the shuffled
        order. The tau rule is a CONJUNCTION: pass is
        ``prediction_change_rate <= tau AND feature_auc_survives``. If
        ``None`` (not supplied), the AUC clause is treated as not-yet-
        evaluated and ``shuffle_robust_pass`` is ``None`` (INCOMPLETE) --
        we never silently assume the feature survived.
    l3_anchor_pred_change_rate:
        If supplied and > tau, the EFFECTIVE tau is auto-promoted to
        ``l3_anchor_pred_change_rate + DEFAULT_SHUFFLE_TAU`` per the
        anchor-relative rule, and the chosen value is reported in
        ``tau_effective`` + ``tau_source``.

    Returns
    -------
    dict with: ``label_change_rate``, ``prediction_change_rate``,
    ``mean_margin_range``, ``shuffle_robust_pass``, plus diagnostic counts
    and the resolved tau. ``result_verdict`` / ``p30x_action`` mirror
    ``summarize_ext05`` so existing consumers keep working.
    """
    rows: List[Dict[str, Any]] = list(orig_results) + list(shuffled_results)

    # ----- prediction_change_rate (per prompt+model, did decoded option content move vs baseline) -----
    by_key: Dict[Any, Dict[int, Any]] = {}
    margins: Dict[Any, List[float]] = {}
    for r in rows:
        key = (r.get("prompt_id"), r.get("model_id"))
        by_key.setdefault(key, {})[int(r["perm_seed"])] = _decode_predicted_content(r)
        margins.setdefault(key, []).append(float(r.get("top_margin", 0.0)))

    pred_changed = 0
    pred_total = 0
    for key, preds in by_key.items():
        seeds = list(preds.keys())
        base_seed = _resolve_baseline_seed(seeds)
        if base_seed is None or base_seed not in preds:
            continue
        other = [s for s in seeds if s != base_seed]
        if not other:
            continue
        pred_total += 1
        if any(preds.get(s) != preds[base_seed] for s in other):
            pred_changed += 1
    prediction_change_rate = pred_changed / pred_total if pred_total else 0.0

    # ----- mean_margin_range (spread of top_margin across seeds per key) -----
    margin_ranges = [max(v) - min(v) for v in margins.values() if len(v) > 1]
    mean_margin_range = (sum(margin_ranges) / len(margin_ranges)) if margin_ranges else 0.0

    # ----- label_change_rate (per prompt, did base-vs-candidate label move) -----
    # A "label" is the same-run damage/acquisition/neutral verdict. We accept a
    # precomputed ``label`` on rows; rows without one simply don't contribute.
    label_by_prompt_seed: Dict[Any, Any] = {}
    prompt_ids = sorted({r.get("prompt_id") for r in rows})
    for pid in prompt_ids:
        for r in rows:
            if r.get("prompt_id") != pid:
                continue
            if "label" in r and r["label"] is not None:
                label_by_prompt_seed[(pid, int(r["perm_seed"]))] = r["label"]

    label_changed = 0
    label_total = 0
    label_prompt_ids = sorted({p for p, _ in label_by_prompt_seed})
    for pid in label_prompt_ids:
        seeds = sorted({s for (p, s) in label_by_prompt_seed if p == pid})
        base_seed = _resolve_baseline_seed(seeds)
        if base_seed is None or (pid, base_seed) not in label_by_prompt_seed:
            continue
        other = [s for s in seeds if s != base_seed]
        if not other:
            continue
        label_total += 1
        base_label = label_by_prompt_seed[(pid, base_seed)]
        if any(label_by_prompt_seed.get((pid, s)) != base_label for s in other):
            label_changed += 1
    label_change_rate = label_changed / label_total if label_total else 0.0

    # ----- anchor-relative tau resolution -----
    tau_effective = float(tau)
    tau_source = "explicit"
    if l3_anchor_pred_change_rate is not None and l3_anchor_pred_change_rate > tau_effective:
        tau_effective = float(l3_anchor_pred_change_rate) + DEFAULT_SHUFFLE_TAU
        tau_source = "anchor_relative_l3"

    # ----- shuffle_robust_pass = (pred_change <= tau) AND (feature AUC survives) -----
    pred_ok = prediction_change_rate <= tau_effective
    if feature_auc_survives is None:
        shuffle_robust_pass: Optional[bool] = None  # INCOMPLETE: AUC clause unevaluated
    else:
        shuffle_robust_pass = bool(pred_ok and feature_auc_survives)

    # ----- verdict / action (mirror summarize_ext05's thresholds) -----
    if label_change_rate > 0.05 or prediction_change_rate > 0.05:
        verdict = "SUPPORTS_EXTERNAL_CLAIM"
        action = "P30X_CHANGE_REQUIRED"
    elif mean_margin_range > 0.05:
        verdict = "WEAK_SIGNAL"
        action = "P30X_OPTIONAL_CELL"
    else:
        verdict = "NO_SIGNAL"
        action = "P30X_NO_CHANGE"

    return {
        "label_change_rate": label_change_rate,
        "prediction_change_rate": prediction_change_rate,
        "mean_margin_range": mean_margin_range,
        "shuffle_robust_pass": shuffle_robust_pass,
        "tau_effective": tau_effective,
        "tau_source": tau_source,
        "feature_auc_survives": feature_auc_survives,
        "prediction_change_pass": pred_ok,
        "label_changed": label_changed,
        "label_total": label_total,
        "prediction_changed": pred_changed,
        "prediction_total": pred_total,
        "result_verdict": verdict,
        "p30x_action": action,
    }


# ---------------------------------------------------------------------------
# Manifest emission (V4 section 2.8 shape)
# ---------------------------------------------------------------------------

def build_option_shuffle_manifest(
    summary: Dict[str, Any],
    *,
    original_choice_order: Sequence[str],
    shuffled_orders_by_seed: Dict[int, Sequence[str]],
    cell_id: Optional[str] = None,
    scorer_name: str = "p30x_option_shuffle",
) -> Dict[str, Any]:
    """Build the ``option_shuffle_manifest.json`` dict (V4 section 2.8).

    Required keys per the runbook: ``original_choice_order``,
    ``shuffled_choice_order_seed``, ``label_change_rate``,
    ``prediction_change_rate``, ``mean_margin_range``,
    ``shuffle_stability_pass``. We additionally surface ``tau_effective`` /
    ``tau_source`` and the raw counts so the manifest is self-documenting
    about the anchor-relative threshold used.

    ``shuffle_stability_pass`` is taken from the summary's
    ``shuffle_robust_pass`` (the canon's name for the same gate). If that
    is ``None`` (AUC clause unevaluated) the manifest reports
    ``shuffle_stability_pass = None`` so a reader cannot mistake an
    INCOMPLETE gate for a pass.
    """
    manifest = {
        "cell_id": cell_id,
        "scorer_name": scorer_name,
        "original_choice_order": list(original_choice_order),
        "shuffled_choice_order_seed": {
            str(seed): list(order) for seed, order in sorted(shuffled_orders_by_seed.items())
        },
        "label_change_rate": summary.get("label_change_rate"),
        "prediction_change_rate": summary.get("prediction_change_rate"),
        "mean_margin_range": summary.get("mean_margin_range"),
        "shuffle_stability_pass": summary.get("shuffle_robust_pass"),
        "tau_effective": summary.get("tau_effective"),
        "tau_source": summary.get("tau_source"),
        "feature_auc_survives": summary.get("feature_auc_survives"),
        "label_changed": summary.get("label_changed"),
        "label_total": summary.get("label_total"),
        "prediction_changed": summary.get("prediction_changed"),
        "prediction_total": summary.get("prediction_total"),
    }
    return manifest


# ---------------------------------------------------------------------------
# End-to-end convenience runner (model supplied by caller; rail stays pure)
# ---------------------------------------------------------------------------

def run_option_shuffle_rail(
    mcq_items: Sequence[Dict[str, Any]],
    score_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    seeds: Sequence[int] = (0, 1, 2),
    tau: float = DEFAULT_SHUFFLE_TAU,
    feature_auc_survives: Optional[bool] = None,
    l3_anchor_pred_change_rate: Optional[float] = None,
    cell_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full shuffle rail over items using a caller-supplied scorer.

    ``score_fn(permuted_item) -> row`` is the ONLY model-touching part and
    is injected by the caller (the rail itself loads no model). The row it
    returns must contain at least ``predicted_choice`` and ``top_margin``;
    the rail fills in ``prompt_id`` / ``perm_seed`` / ``model_id`` from the
    permuted item if the scorer omits them.

    Returns ``{"summary": ..., "manifest": ..., "rows": [...]}``.
    """
    rows: List[Dict[str, Any]] = []
    shuffled_orders_by_seed: Dict[int, List[str]] = {}
    original_order: List[str] = []

    for item in mcq_items:
        for seed in seeds:
            permuted = shuffle_options(item, seed)
            if seed == _resolve_baseline_seed(list(seeds)):
                if not original_order:
                    original_order = list(permuted["order"])
            else:
                shuffled_orders_by_seed.setdefault(seed, list(permuted["order"]))
            row = dict(score_fn(permuted))
            row.setdefault("prompt_id", permuted.get("prompt_id"))
            row.setdefault("perm_seed", seed)
            row.setdefault("model_id", permuted.get("model_id", "candidate"))
            rows.append(row)

    summary = summarize_shuffle(
        rows,
        [],
        tau=tau,
        feature_auc_survives=feature_auc_survives,
        l3_anchor_pred_change_rate=l3_anchor_pred_change_rate,
    )
    manifest = build_option_shuffle_manifest(
        summary,
        original_choice_order=original_order,
        shuffled_orders_by_seed=shuffled_orders_by_seed,
        cell_id=cell_id,
    )
    return {"summary": summary, "manifest": manifest, "rows": rows}


__all__ = [
    "DEFAULT_SHUFFLE_TAU",
    "shuffle_options",
    "shuffle_seeds_for_item",
    "summarize_shuffle",
    "build_option_shuffle_manifest",
    "run_option_shuffle_rail",
]
