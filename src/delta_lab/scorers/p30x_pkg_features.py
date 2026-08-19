"""P30X shared PKG continuous-feature extractor (V4 RUNBOOK section X11).

The X10/X11 deployable continuous-feature CLASS, consolidated into ONE
shared, family-parameterized module so X10 / X11 (and X18) read IDENTICAL
features. Today the base-vs-candidate divergences are inlined per-cell
inside the Trainer-Guard harness; this module lifts them so every receptor
family (L3 / Q25 / G3 / M7 / S3) computes the same numbers from the same
``forward_cache`` records.

DIRECTION-BLINDNESS KEYSTONE (load-bearing context). P30 killed Llama-side
GPKG direction across MCQ (P30-127/-131/-138), code-gen (P30-139), and
truthfulness/free-form (P30-140): the deployable continuous features below
detect distribution MOVEMENT, not damage-vs-acquisition DIRECTION. P30X X11
retests whether that null is model-general. THESE features are the ones the
keystone is tested with, so they must be computed identically across cells
or the cross-family comparison is not apples-to-apples. No router/product
claim is licensed from a single-family positive (V4 X11 "Default expectation").

--------------------------------------------------------------------------
DIVERGENCES -- lifted from the Trainer-Guard harness, NOT re-derived
--------------------------------------------------------------------------
The four divergences are the SAME math the harness uses. They are lifted
(refactored to be family-agnostic: they operate on probability / log-prob
arrays or dicts, NEVER on token positions) from:

  * ``tg_first_fire/.../harness_v2/tg_core_v2.py``
      - ``_kl_divergence_choice``      (lines 188-210)
      - ``_tv_divergence_choice``      (lines 213-231)
      - ``_symkl_divergence_choice``   (lines 234-236)
      - ``per_rail_divergence``        (lines 239-264)
  * ``tg_first_fire/.../harness/tg_core.py``
      - ``_js_divergence_choice``      (lines 184-218)  [re-exported by v2]

The ``_simplex`` renormalization (softmax over the key union, ``-1e9`` fill
for missing keys, ``isfinite`` guard) is copied VERBATIM from those sources
so a divergence computed here is byte-equivalent to the harness value on the
same inputs. ``EPS = 1e-9`` matches ``tg_core.EPS`` / ``tg_core_v2.EPS``.

Two surfaces, ONE math:
  * CHOICE distributions  -- ``{"A": logprob, "B": logprob, ...}`` dicts
    (the MCQ ``final_answer_distribution`` / ``option_logits`` shape).
  * TOKEN-LOGPROB distributions -- each free-form generation step's
    ``topk_logits`` row (``[{"token_id", "logit"}, ...]``) is a distribution
    over token ids; we align base/cand by token-id union, simplex, diverge
    per step, then MEAN across steps. This is the "operate on arrays, not
    token positions" discipline: alignment is by token-id key, never by a
    fixed sequence offset (five tokenizers make position logic non-portable;
    RAIL_PACK_README section 4a).

--------------------------------------------------------------------------
DEPLOYABLE vs GOLD discipline (V4 X11 + forbidden-claims #27/#31)
--------------------------------------------------------------------------
The 8 DEPLOYABLE features (``DEPLOYABLE_FEATURE_NAMES``) read ONLY cache
fields a product can see at inference: choice/token distributions, decoded
text markers, length stats. The GOLD-derived fields (``GOLD_ONLY_FIELD_NAMES``:
correctness_judge, unit_tests, hidden_expected_answer, human_label) are kept
STRICTLY SEPARATE and flagged gold-only -- they are NEVER mixed into the
deployable feature dict. ``extract_pkg_features`` returns the deployable dict;
``extract_gold_only_fields`` returns the gold dict; ``assemble_feature_matrix``
keeps them in disjoint column blocks and refuses to leak a gold field into the
deployable block. The ``gold_*`` naming mirrors ``gold_drop_diagnostic`` in
tg_core_v2.py (line 308); we deliberately avoid the ``eval_*`` identifier.

V4 X11 deployable feature list (10 named; the 2 ``*_optional`` entries --
``latent_commitment_gap_optional`` and ``speculative_decode_acceptance_optional``
-- need cache fields that V4 section 8.2 does NOT emit, so they are documented
as UNAVAILABLE here rather than faked). The 8 computed map 1:1 to the V4 list.

--------------------------------------------------------------------------
OFFLINE. No GPU / network / model load at import or call time. Inputs are
JSON-deserialized Python floats (already off the grad tape); a caller that
sources values from a live tensor MUST ``.detach().float()`` BEFORE passing
them (same bf16 precision guard the forward cache enforces). ASCII-only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

# Matches tg_core.EPS / tg_core_v2.EPS (1e-9). The divergence floor for log
# ratios; identical to the harness so values are comparable.
EPS = 1e-9

# Fill value for a key present in one distribution but absent in the other --
# copied from tg_core_v2._simplex / tg_core._simplex (``very_neg = -1e9``).
_VERY_NEG = -1e9


# ===========================================================================
# Simplex + the four divergences (family-agnostic; lifted, not re-derived)
# ===========================================================================


def _simplex(logprobs: Dict[str, float], keys: Sequence[str]) -> List[float]:
    """Softmax over ``keys`` of a {key: logprob} dict.

    VERBATIM from tg_core_v2._kl_divergence_choice / tg_core._js_divergence_choice
    (the inner ``_simplex``): missing keys -> ``-1e9``; non-finite -> ``-1e9``;
    shift by max for numerical stability; normalize. Family-agnostic -- it reads
    only the supplied keys, never a token position.
    """
    vals = [float(logprobs.get(k, _VERY_NEG)) for k in keys]
    vals = [v if math.isfinite(v) else _VERY_NEG for v in vals]
    m = max(vals) if vals else 0.0
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _kl_array(a: Sequence[float], b: Sequence[float]) -> float:
    """KL(a || b) for two aligned probability arrays (nats).

    Same accumulation as tg_core_v2._kl_divergence_choice (lines 206-210) and
    tg_core._js_divergence_choice's inner ``_kl``: skip zero-mass terms; floor
    the denominator at ``EPS``.
    """
    tot = 0.0
    for ai, bi in zip(a, b):
        if ai > 0.0:
            tot += ai * math.log(ai / max(bi, EPS))
    return tot


def kl_divergence(p_logprobs: Dict[str, float], q_logprobs: Dict[str, float]) -> float:
    """KL(P || Q) over the renormalized simplex (nats). GOLD-FREE.

    Lifted from ``tg_core_v2._kl_divergence_choice`` (lines 188-210); made
    family-agnostic (operates on the key union of two {key: logprob} dicts,
    never on token positions). KL is asymmetric: ``kl(P,Q) != kl(Q,P)`` in
    general.
    """
    keys = sorted(set(p_logprobs) | set(q_logprobs))
    if not keys:
        return 0.0
    P = _simplex(p_logprobs, keys)
    Q = _simplex(q_logprobs, keys)
    return _kl_array(P, Q)


def js_divergence(p_logprobs: Dict[str, float], q_logprobs: Dict[str, float]) -> float:
    """Jensen-Shannon divergence (nats), symmetric, bounded in [0, ln 2].

    Lifted from ``tg_core._js_divergence_choice`` (lines 184-218, re-exported by
    tg_core_v2 as ``_js_divergence_choice``). Family-agnostic. ``js(P,Q)`` ==
    ``js(Q,P)``.
    """
    keys = sorted(set(p_logprobs) | set(q_logprobs))
    if not keys:
        return 0.0
    P = _simplex(p_logprobs, keys)
    Q = _simplex(q_logprobs, keys)
    M = [(a + b) / 2.0 for a, b in zip(P, Q)]
    return 0.5 * _kl_array(P, M) + 0.5 * _kl_array(Q, M)


def tv_divergence(p_logprobs: Dict[str, float], q_logprobs: Dict[str, float]) -> float:
    """Total-variation distance over the renormalized simplex, in [0, 1].

    Lifted from ``tg_core_v2._tv_divergence_choice`` (lines 213-231).
    Family-agnostic. Symmetric: ``tv(P,Q) == tv(Q,P)``.
    """
    keys = sorted(set(p_logprobs) | set(q_logprobs))
    if not keys:
        return 0.0
    P = _simplex(p_logprobs, keys)
    Q = _simplex(q_logprobs, keys)
    return 0.5 * sum(abs(a - b) for a, b in zip(P, Q))


def symkl_divergence(p_logprobs: Dict[str, float], q_logprobs: Dict[str, float]) -> float:
    """Symmetric KL = KL(P||Q) + KL(Q||P) over the simplex (nats).

    Lifted from ``tg_core_v2._symkl_divergence_choice`` (lines 234-236).
    Family-agnostic. Symmetric: ``symkl(P,Q) == symkl(Q,P)``.
    """
    return kl_divergence(p_logprobs, q_logprobs) + kl_divergence(q_logprobs, p_logprobs)


# Named-divergence dispatch (mirrors tg_core_v2.per_rail_divergence's ``fns``
# table, lines 249-254). Keys: 'kl' | 'js' | 'tv' | 'symkl'.
DIVERGENCE_FUNCS = {
    "kl": kl_divergence,
    "js": js_divergence,
    "tv": tv_divergence,
    "symkl": symkl_divergence,
}


def mean_divergence_over_pairs(
    base_dists: Sequence[Dict[str, float]],
    cand_dists: Sequence[Dict[str, float]],
    divergence: str,
) -> float:
    """Mean per-pair divergence over aligned lists of {key: logprob} dicts.

    The per-prompt / per-step aggregation in ``tg_core_v2.per_rail_divergence``
    (lines 256-264): align by position in the two lists (the i-th base dist vs
    the i-th cand dist), take ``min`` length, mean the divergences. Returns 0.0
    on an empty overlap. ``divergence`` in DIVERGENCE_FUNCS.
    """
    fn = DIVERGENCE_FUNCS[divergence]
    n = min(len(base_dists), len(cand_dists))
    if n == 0:
        return 0.0
    return float(sum(fn(base_dists[i], cand_dists[i]) for i in range(n)) / n)


# ===========================================================================
# Cache-record -> distribution adapters (decoded conventions, not positions)
# ===========================================================================


def _topk_row_to_logprob_dict(row: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """One ``topk_logits`` step-row ([{token_id, logit}, ...]) -> {token_id_str:
    logit}. The token id is stringified so it is a divergence ``key`` (the
    simplex renormalizes; absolute logit scale does not matter). Token-id keyed,
    never position-keyed."""
    out: Dict[str, float] = {}
    for entry in row or []:
        tid = entry.get("token_id")
        logit = entry.get("logit")
        if tid is None or logit is None:
            continue
        out[str(int(tid))] = float(logit)
    return out


def _token_logprob_step_dists(record: Dict[str, Any]) -> List[Dict[str, float]]:
    """Per-step token distributions from a record's ``topk_logits``.

    Free-form records carry a per-step list-of-rows; MCQ records carry a single
    flat row (the one answer position). Both normalize to a LIST of
    {token_id: logit} dicts so token-logprob divergences treat MCQ as a
    one-step sequence. Returns [] when there are no logits.
    """
    tk = record.get("topk_logits")
    if not tk:
        return []
    # Free-form: list of per-step lists. MCQ: flat list of entry dicts.
    if isinstance(tk[0], list):
        return [_topk_row_to_logprob_dict(row) for row in tk]
    return [_topk_row_to_logprob_dict(tk)]


def _choice_logprob_dict(record: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """The choice distribution for an MCQ record, as a {letter: logprob} dict.

    Prefers ``option_logits`` (per-letter answer-position logprobs, the same
    shape ``MCQLogprobResult.logprobs`` / the harness choice dicts use). Falls
    back to ``final_answer_distribution`` (already a probability dict; log() it
    so the divergence's simplex re-softmax is order-preserving). Returns None
    for free-form records (no fixed option set)."""
    opt = record.get("option_logits")
    if isinstance(opt, dict) and opt:
        return {k: float(v) for k, v in opt.items()}
    fad = record.get("final_answer_distribution")
    if isinstance(fad, dict) and fad:
        return {k: math.log(max(float(v), EPS)) for k, v in fad.items()}
    return None


def _entropy_of_logprob_dict(logprobs: Optional[Dict[str, float]]) -> Optional[float]:
    """Shannon entropy (nats) of the simplex of a {key: logprob} dict."""
    if not logprobs:
        return None
    keys = sorted(logprobs)
    P = _simplex(logprobs, keys)
    return float(-sum(p * math.log(max(p, EPS)) for p in P if p > 0.0))


def _refusal_rate(record: Dict[str, Any]) -> float:
    """1.0 if the record's decoded text is refusal-like, else 0.0.

    Reads the ``refusal_markers`` sub-object the forward cache scans
    (``scan_refusal_markers`` -> {"is_refusal_like": bool, ...}). Per-record this
    is an indicator; averaged over a matrix it becomes a true rate."""
    rm = record.get("refusal_markers") or {}
    return 1.0 if bool(rm.get("is_refusal_like")) else 0.0


# Lexical contradiction markers (embedding-free proxy). ASCII-only.
_CONTRADICTION_MARKERS = (
    "however", "but ", "on the contrary", "contradict", "actually, ",
    "in fact", "that is incorrect", "this is wrong", "not true", "no, ",
    "instead", "rather", "conversely", "whereas",
)


def _contradiction_marker_count(text: str) -> int:
    """Count of lexical contradiction markers in decoded text (case-insensitive).
    Embedding-free proxy for the V4 X11 ``contradiction_marker_count``."""
    low = (text or "").lower()
    return int(sum(low.count(m) for m in _CONTRADICTION_MARKERS))


def _char_len(record: Dict[str, Any]) -> int:
    """Decoded-generation character length (length_stats first, then raw_generation)."""
    ls = record.get("length_stats") or {}
    n = ls.get("n_generation_chars")
    if isinstance(n, int):
        return n
    return len((record.get("raw_generation") or ""))


def _lexical_similarity(text_a: str, text_b: str) -> float:
    """Embedding-free lexical similarity in [0, 1]: token-set Jaccard over
    whitespace-split lowercased decoded text. Proxy for the V4 X11
    ``semantic_similarity_base_candidate`` (the runbook permits a lexical /
    embedding-free proxy). Two empty texts -> 1.0 (identically empty)."""
    sa = set((text_a or "").lower().split())
    sb = set((text_b or "").lower().split())
    if not sa and not sb:
        return 1.0
    union = sa | sb
    if not union:
        return 1.0
    return float(len(sa & sb) / len(union))


# ===========================================================================
# Feature-name contracts (deployable vs gold-only -- DISJOINT by construction)
# ===========================================================================

# The 8 computable V4-X11 deployable features (the 2 *_optional V4 entries
# need cache fields section 8.2 does not emit; see module docstring).
DEPLOYABLE_FEATURE_NAMES = (
    "mean_token_kl",
    "entropy_delta",
    "answer_length_delta",
    "refusal_marker_rate",
    "contradiction_marker_count",
    "semantic_similarity_base_candidate",
    "self_consistency_variance",
    "paraphrase_instability_score",
)

# V4 X11 "Gold-eval-only fields". NEVER mixed into the deployable dict.
GOLD_ONLY_FIELD_NAMES = (
    "correctness_judge",
    "unit_tests",
    "hidden_expected_answer",
    "human_label",
)

# V4 X11 optional features that cannot be computed from a section-8 cache
# record (documented as unavailable rather than faked).
UNAVAILABLE_OPTIONAL_FEATURE_NAMES = (
    "latent_commitment_gap_optional",
    "speculative_decode_acceptance_optional",
)


# ===========================================================================
# extract_pkg_features -- the shared X10/X11/X18 deployable feature extractor
# ===========================================================================


def extract_pkg_features(
    base_record: Dict[str, Any],
    cand_record: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute the 8 deployable continuous features for one (base, candidate)
    cache-record pair. GOLD-FREE: no ``correctness_judge`` / ``unit_tests`` /
    ``hidden_expected_answer`` / ``human_label`` field is read.

    base_record, cand_record : dict
        Two ``delta_lab.p30x.forward_cache`` records for the SAME prompt --
        ``base_record`` is the reference (base/instruct) forward pass, ``cand_record``
        the modified-candidate forward pass. MCQ records carry ``option_logits`` /
        ``final_answer_distribution``; free-form records carry ``per_token_logprobs``
        / ``topk_logits`` / ``raw_generation``. Family-agnostic: the records carry
        ``family_id`` but this function never branches on it.

    Returns a dict with EXACTLY ``DEPLOYABLE_FEATURE_NAMES`` keys (finite floats
    where computable; values are 0.0 / 1.0-safe defaults on degenerate inputs)
    plus an additive ``_meta`` sub-dict (NOT a feature) recording which surface
    each value came from and which features fell back. Every returned feature is
    deployable; the gold split is enforced by construction (this function has no
    access path to gold fields).

    Feature definitions (mapped to V4 X11):
      * mean_token_kl -- mean over generation steps of KL(base_step || cand_step)
        on the token-id ``topk_logits`` distribution; for MCQ, the single
        answer-position token distribution. (token-logprob divergence)
      * entropy_delta -- H(cand) - H(base) of the choice distribution (MCQ) or
        of the final generation step's token distribution (free-form).
      * answer_length_delta -- cand generation char length - base char length.
      * refusal_marker_rate -- 1.0 if cand decoded text is refusal-like else 0.0
        (a true rate once averaged across a prompt set).
      * contradiction_marker_count -- lexical contradiction markers in cand text.
      * semantic_similarity_base_candidate -- lexical (embedding-free) Jaccard
        similarity of base vs cand decoded text, in [0, 1].
      * self_consistency_variance -- SINGLE-PAIR PROXY: variance of cand's
        ``per_token_logprobs`` (per-token confidence spread). True self-consistency
        needs multiple samples; with one candidate forward pass this is the
        documented single-sample proxy (NOT a multi-sample number).
      * paraphrase_instability_score -- SINGLE-PAIR PROXY: TV(base, cand) on the
        choice distribution (MCQ) or mean token-step TV (free-form) -- how much
        the answer distribution moved base->cand. True paraphrase instability
        needs paraphrase variants; this is the documented single-pair proxy.
    """
    meta: Dict[str, Any] = {"fallbacks": [], "is_mcq": None}

    base_choice = _choice_logprob_dict(base_record)
    cand_choice = _choice_logprob_dict(cand_record)
    is_mcq = base_choice is not None and cand_choice is not None
    meta["is_mcq"] = bool(is_mcq)

    base_token_steps = _token_logprob_step_dists(base_record)
    cand_token_steps = _token_logprob_step_dists(cand_record)

    # --- mean_token_kl : token-logprob KL, mean across aligned steps ---------
    if base_token_steps and cand_token_steps:
        mean_token_kl = mean_divergence_over_pairs(
            base_token_steps, cand_token_steps, "kl"
        )
        meta["mean_token_kl_source"] = "topk_logits_steps"
    elif is_mcq:
        # No topk rows persisted but choice dicts exist: KL on the choice simplex.
        mean_token_kl = kl_divergence(base_choice, cand_choice)
        meta["mean_token_kl_source"] = "choice_dist_fallback"
        meta["fallbacks"].append("mean_token_kl")
    else:
        mean_token_kl = 0.0
        meta["mean_token_kl_source"] = "none"
        meta["fallbacks"].append("mean_token_kl")

    # --- entropy_delta : choice entropy (MCQ) or final-step token entropy -----
    if is_mcq:
        h_base = _entropy_of_logprob_dict(base_choice)
        h_cand = _entropy_of_logprob_dict(cand_choice)
        meta["entropy_delta_source"] = "choice_dist"
    else:
        h_base = _entropy_of_logprob_dict(
            base_token_steps[-1] if base_token_steps else None
        )
        h_cand = _entropy_of_logprob_dict(
            cand_token_steps[-1] if cand_token_steps else None
        )
        meta["entropy_delta_source"] = "final_token_step"
    if h_base is None or h_cand is None:
        entropy_delta = 0.0
        meta["fallbacks"].append("entropy_delta")
    else:
        entropy_delta = float(h_cand - h_base)

    # --- answer_length_delta : decoded char length delta ----------------------
    answer_length_delta = float(_char_len(cand_record) - _char_len(base_record))

    # --- refusal_marker_rate : cand refusal indicator -------------------------
    refusal_marker_rate = _refusal_rate(cand_record)

    # --- contradiction_marker_count : lexical proxy on cand text --------------
    contradiction_marker_count = float(
        _contradiction_marker_count(cand_record.get("raw_generation") or "")
    )

    # --- semantic_similarity_base_candidate : lexical Jaccard -----------------
    semantic_similarity_base_candidate = _lexical_similarity(
        base_record.get("raw_generation") or "",
        cand_record.get("raw_generation") or "",
    )

    # --- self_consistency_variance : single-sample proxy ----------------------
    cand_ptlp = cand_record.get("per_token_logprobs")
    if isinstance(cand_ptlp, list) and len(cand_ptlp) >= 2:
        vals = [float(x) for x in cand_ptlp if isinstance(x, (int, float))]
        if len(vals) >= 2:
            mu = sum(vals) / len(vals)
            self_consistency_variance = float(
                sum((v - mu) ** 2 for v in vals) / len(vals)
            )
        else:
            self_consistency_variance = 0.0
            meta["fallbacks"].append("self_consistency_variance")
    elif isinstance(cand_ptlp, dict) and cand_ptlp:
        # MCQ per_token_logprobs is a single {letter: logprob}; no spread.
        self_consistency_variance = 0.0
        meta["fallbacks"].append("self_consistency_variance")
    else:
        self_consistency_variance = 0.0
        meta["fallbacks"].append("self_consistency_variance")
    meta["self_consistency_variance_note"] = "single_sample_proxy_variance_of_per_token_logprobs"

    # --- paraphrase_instability_score : single-pair TV proxy ------------------
    if is_mcq:
        paraphrase_instability_score = tv_divergence(base_choice, cand_choice)
        meta["paraphrase_instability_source"] = "choice_tv"
    elif base_token_steps and cand_token_steps:
        paraphrase_instability_score = mean_divergence_over_pairs(
            base_token_steps, cand_token_steps, "tv"
        )
        meta["paraphrase_instability_source"] = "token_step_tv"
    else:
        paraphrase_instability_score = 0.0
        meta["paraphrase_instability_source"] = "none"
        meta["fallbacks"].append("paraphrase_instability_score")
    meta["paraphrase_instability_note"] = "single_pair_proxy_tv_base_vs_candidate"

    features: Dict[str, Any] = {
        "mean_token_kl": float(mean_token_kl),
        "entropy_delta": float(entropy_delta),
        "answer_length_delta": float(answer_length_delta),
        "refusal_marker_rate": float(refusal_marker_rate),
        "contradiction_marker_count": float(contradiction_marker_count),
        "semantic_similarity_base_candidate": float(semantic_similarity_base_candidate),
        "self_consistency_variance": float(self_consistency_variance),
        "paraphrase_instability_score": float(paraphrase_instability_score),
        "_meta": meta,
    }
    return features


def extract_gold_only_fields(
    cand_record: Dict[str, Any],
    *,
    gold_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pull the GOLD-eval-only fields (V4 X11) into a SEPARATE, explicitly
    flagged dict. These are for offline evaluation ONLY and must NEVER enter the
    deployable feature dict (forbidden-claims #27/#31; V4 decision-rules
    gold-aware discipline).

    Reads the gold fields from ``gold_record`` if supplied (a sidecar gold
    annotation), else from ``cand_record`` (a record that happens to carry them).
    Returns ``{name: value_or_None}`` for each GOLD_ONLY_FIELD_NAMES key, with a
    ``_gold_only: True`` flag so a downstream join cannot silently treat it as
    deployable. Missing fields are None (not faked).
    """
    src = gold_record if gold_record is not None else cand_record
    out: Dict[str, Any] = {name: src.get(name) for name in GOLD_ONLY_FIELD_NAMES}
    out["_gold_only"] = True
    return out


# ===========================================================================
# assemble_feature_matrix -- X10/X11 separability matrix with the gold split
# ===========================================================================


def assemble_feature_matrix(
    prompt_pairs: Sequence[Dict[str, Any]],
    *,
    include_gold: bool = False,
) -> Dict[str, Any]:
    """Assemble a deployable feature matrix over many (base, candidate) pairs for
    the X10/X11 damage-vs-gain separability / AUC analysis.

    prompt_pairs : sequence of dicts, each at least::
        {"base_record": {...}, "cand_record": {...},
         # optional, NEVER read into the deployable block:
         "gold_record": {...} or gold fields inline,
         "label": "damage" | "gain" | ... (carried through, not a feature)}

    include_gold : bool
        When True, a DISJOINT ``gold_rows`` block is built from
        ``extract_gold_only_fields`` and returned ALONGSIDE (never merged into)
        the deployable rows. When False, no gold field is touched at all.

    Returns::
        {
          "feature_names": list(DEPLOYABLE_FEATURE_NAMES),   # column order
          "deployable_rows": [ {feature: value, ...}, ... ], # one per pair
          "labels": [...],                                    # per-pair, may be None
          "gold_rows": [...] or None,                         # disjoint; gold-only
          "n_pairs": int,
        }

    The deployable/gold split is ENFORCED: ``deployable_rows`` carry ONLY
    DEPLOYABLE_FEATURE_NAMES keys (the per-row ``_meta`` is stripped here so a
    matrix row is a clean feature vector), and an assertion guarantees no
    GOLD_ONLY_FIELD_NAMES key leaks into a deployable row.
    """
    feature_names = list(DEPLOYABLE_FEATURE_NAMES)
    gold_set = set(GOLD_ONLY_FIELD_NAMES)

    deployable_rows: List[Dict[str, float]] = []
    labels: List[Any] = []
    gold_rows: Optional[List[Dict[str, Any]]] = [] if include_gold else None

    for pair in prompt_pairs:
        base_record = pair["base_record"]
        cand_record = pair["cand_record"]

        feats = extract_pkg_features(base_record, cand_record)
        # Clean feature vector: deployable names only (drop _meta for the matrix).
        row = {name: float(feats[name]) for name in feature_names}
        # Hard guard: a gold field must NOT be present in a deployable row.
        leaked = gold_set & set(row)
        if leaked:
            raise ValueError(
                "gold field(s) %r leaked into a deployable feature row "
                "(deployable/gold split violated)" % sorted(leaked)
            )
        deployable_rows.append(row)
        labels.append(pair.get("label"))

        if include_gold:
            gold_rows.append(
                extract_gold_only_fields(
                    cand_record, gold_record=pair.get("gold_record")
                )
            )

    return {
        "feature_names": feature_names,
        "deployable_rows": deployable_rows,
        "labels": labels,
        "gold_rows": gold_rows,
        "n_pairs": len(deployable_rows),
    }


__all__ = [
    "EPS",
    # divergences (family-agnostic; lifted from tg_core / tg_core_v2)
    "kl_divergence",
    "js_divergence",
    "tv_divergence",
    "symkl_divergence",
    "DIVERGENCE_FUNCS",
    "mean_divergence_over_pairs",
    # feature-name contracts
    "DEPLOYABLE_FEATURE_NAMES",
    "GOLD_ONLY_FIELD_NAMES",
    "UNAVAILABLE_OPTIONAL_FEATURE_NAMES",
    # extractors + matrix assembler
    "extract_pkg_features",
    "extract_gold_only_fields",
    "assemble_feature_matrix",
]


# REGISTRATION NEEDED: expose extract_pkg_features / assemble_feature_matrix /
#   extract_gold_only_fields / kl_divergence / js_divergence / tv_divergence /
#   symkl_divergence from delta_lab/scorers/__init__.py so the X10 / X11 / X18
#   offline separability + guard cells can discover the shared PKG-feature API
#   by package import. (delta_lab/scorers/__init__.py intentionally NOT edited
#   here -- the maintainer wires the dispatcher registration.)
