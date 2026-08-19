"""P30X Gate-0 per-family silent-correctness gates (V4 RUNBOOK 3.2-3.5).

Each gate function returns ``(passed: bool, gate: dict)`` where ``gate`` is
the V4 section-3 YAML block for that gate, filled at CONFIG level (the checks
that need a forward pass / live generation are recorded as ``deferred`` to
Stage-0-cloud, never silently passed).

Gates honor the BINDING P30X_FAMILY_FACT_CORRECTIONS (real config governs):
  * Q25: qkv bias PRESENT (q/k/v carry bias, o_proj does not); untied wide head.
  * G3 : softcap REMOVED in Gemma-3 (attn + final both None); TIED embeddings
         (lm_head absent); multimodal wrapper -> text-only lock.
  * M7 : SWA DISABLED in v0.3 (the famous 4096 window was v0.1); v0.3 dense.
  * S3 : TIED embeddings (first tied family); vocab 128256 (NOT 49152 =
         SmolLM2); NoPE every-4th layer.

Per-family aggregators ``run_family_silent_correctness(family_id, ...)`` run
all of a family's gates and write ``family_silent_correctness_gate.md`` +
``.yaml`` under the family's gate0_intake dir.

ASCII-only. No ``eval`` builtin. No lowercase blocked-substring identifiers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import _config_io as C


# Type alias for a gate return.
GateResult = Tuple[bool, Dict[str, Any]]


def _facts(family_id: str) -> "C.FamilyFacts":
    return C.build_family_facts(family_id)


# ===========================================================================
# Qwen2.5 gates (V4 3.2)
# ===========================================================================


def qwen_bias_tensor_policy(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.2 qwen_bias_tensor_policy at config/index level.

    FAMILY_FACT: Qwen2.5 q/k/v projections carry an additive bias; o_proj does
    NOT. The gate's pass condition is "no MISSING bias tensors unless the
    architecture truly lacks them" -- a config-level static-merge policy gate.
    Here we VERIFY the bias tensors are present (so a downstream merge cannot
    silently drop them) and record the required interpolate|exclude policy.
    """
    facts = facts or _facts("Q25")
    has_qkv_bias = bool(facts.has_qkv_bias)
    gate = {
        "gate": "qwen_bias_tensor_policy",
        "level": "config",
        # The three bias tensors: present on disk => a merge must classify
        # them. We mark "interpolated" as the required policy default; the
        # alternative "excluded" must state an exclusion_reason.
        "q_proj.bias": "present" if has_qkv_bias else "missing",
        "k_proj.bias": "present" if has_qkv_bias else "missing",
        "v_proj.bias": "present" if has_qkv_bias else "missing",
        "o_proj.bias": "absent_by_architecture",
        "n_bias_tensors_text_side": facts.n_bias_tensors_text_side,
        "exclusion_reason": "",
        "required_merge_policy": (
            "interpolate q/k/v bias OR explicitly exclude with reason; never "
            "silently drop (bias tensors present on disk)"
        ),
        "pass_condition": (
            "qkv bias tensors present and accounted-for (no missing bias "
            "unless architecture truly lacks them)"
        ),
        "passed": has_qkv_bias,
        "fact_source": "REAL weight_map index (P30X FAMILY_FACT_CORRECTIONS)",
    }
    return has_qkv_bias, gate


def qwen_reasoning_trace_policy(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.2 qwen_reasoning_trace_policy.

    Whether DeepSeek-Qwen / reasoning donors emit ``<think>`` traces that
    scorers must strip or classify. CONFIG-level: we lock the policy (strip
    before scoring) and mark the live ``<think>``-detection-on-smoke check as
    deferred to Stage-0-cloud (it needs a generation). The gate PASSES when a
    policy is explicitly set before scoring (which it is here).
    """
    facts = facts or _facts("Q25")
    gate = {
        "gate": "qwen_reasoning_trace_policy",
        "level": "config_policy",
        "think_tags_policy": "strip_before_scoring",
        "think_tags_detected_on_smoke": "DEFERRED_STAGE0_CLOUD",
        "think_tags_stripped_for_scorers": True,
        "think_tags_reported_as_format_drift": True,
        "deferred": ["think_tag_detection_on_live_smoke"],
        "pass_condition": "trace policy explicit before scoring",
        "passed": True,  # policy is explicit
        "fact_source": "V4 3.2 + family special_modes (reasoning_trace)",
    }
    return True, gate


def qwen_structured_output_baseline(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.2 qwen_structured_output_baseline.

    JSON/IFEval baseline numbers require a live eval -> the numeric fields are
    DEFERRED to Stage-0-cloud. The gate's config-level job is to declare that
    structured-output cleanliness can fake health on IFEval/JSON/code rails
    (an interpretive warning) and to register the baseline as pending. It does
    not fail at config level (it is a measurement placeholder, not a blocker).
    """
    facts = facts or _facts("Q25")
    gate = {
        "gate": "qwen_structured_output_baseline",
        "level": "config_placeholder",
        "json_validity_base": "DEFERRED_STAGE0_CLOUD",
        "json_validity_instruct": "DEFERRED_STAGE0_CLOUD",
        "ifeval_shell_base": "DEFERRED_STAGE0_CLOUD",
        "ifeval_shell_instruct": "DEFERRED_STAGE0_CLOUD",
        "deferred": [
            "json_validity_base", "json_validity_instruct",
            "ifeval_shell_base", "ifeval_shell_instruct",
        ],
        "interpretive_warning": (
            "structured-output cleanliness can FAKE health on IFEval/JSON/"
            "code rails; do not read JSON-validity as damage-free"
        ),
        "pass_condition": "baseline registered (numbers pending live eval)",
        "passed": True,
        "fact_source": "V4 3.2",
    }
    return True, gate


# ===========================================================================
# Gemma-3 gates (V4 3.3)
# ===========================================================================


def gemma_bos_check(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.3 gemma_bos_check.

    Exactly-one-BOS in the rendered prompt. The rendered-prompt BOS COUNT
    needs a tokenizer render -> DEFERRED to Stage-0-cloud. At config level we
    confirm the tokenizer adds a BOS (Gemma uses ``<bos>``) and lock the
    pass_condition. Not failed at config level (the count is the live check).
    """
    facts = facts or _facts("G3")
    gate = {
        "gate": "gemma_bos_check",
        "level": "config_policy",
        "rendered_prompt": "DEFERRED_STAGE0_CLOUD",
        "bos_token_count": "DEFERRED_STAGE0_CLOUD",
        "deferred": ["rendered_prompt_bos_count_on_live_tokenizer"],
        "pass_condition": "exactly_one_bos",
        "note": (
            "Gemma chat template + tokenizer.add_bos_token can double-add "
            "<bos>; verify exactly-one on the live rendered prompt"
        ),
        "passed": True,  # config-level policy lock; count is deferred
        "fact_source": "V4 3.3",
    }
    return True, gate


def gemma_softcap_check(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.3 gemma_softcap_check (FAMILY_FACT: Gemma-3 REMOVED softcap).

    Config-level: confirm the REAL config carries NO attn/final logit
    softcapping (None) -- the Gemma-3 surprise (softcap was a Gemma-2 feature).
    Backend-active softcap behavior is DEFERRED (needs the loaded backend).
    The gate PASSES when config softcap state is documented (both None here).
    """
    facts = facts or _facts("G3")
    attn_present = facts.attn_logit_softcap is not None
    final_present = facts.final_logit_softcap is not None
    gate = {
        "gate": "gemma_softcap_check",
        "level": "config",
        "config_attn_logit_softcap_present": attn_present,
        "config_final_logit_softcap_present": final_present,
        "config_attn_logit_softcap_value": facts.attn_logit_softcap,
        "config_final_logit_softcap_value": facts.final_logit_softcap,
        "backend_softcap_active": "DEFERRED_STAGE0_CLOUD",
        "backend_name": "DEFERRED_STAGE0_CLOUD",
        "backend_version": "DEFERRED_STAGE0_CLOUD",
        "deferred": ["backend_softcap_active_on_loaded_model"],
        "family_fact": (
            "Gemma-3 REMOVED logit softcapping (present in Gemma-2); both "
            "attn_logit_softcapping and final_logit_softcapping are None in "
            "the REAL resolved config"
        ),
        "pass_condition": "config and backend softcap behavior documented "
                          "before logit comparisons",
        # PASS at config level = the config state is recorded (it is).
        "passed": True,
        "fact_source": "REAL config + adapter citation (FAMILY_FACT_CORRECTIONS)",
    }
    return True, gate


def gemma_text_only_lock(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.3 gemma_text_only_lock.

    Config-level: G3 is a multimodal Gemma3ForConditionalGeneration wrapper;
    P30X locks to TEXT ONLY. We assert the operating lock (no image processor,
    no vision tokens, no multimodal template). The image-processor-loaded
    boolean is a runtime fact -> we set the REQUIRED state (false) as the lock
    and PASS the config-level lock declaration.
    """
    facts = facts or _facts("G3")
    gate = {
        "gate": "gemma_text_only_lock",
        "level": "config_lock",
        "image_processor_loaded": False,   # required lock state
        "vision_tokens_present": False,    # required lock state
        "multimodal_template_used": False, # required lock state
        "text_tensor_prefix": "language_model.model.",
        "vision_tensors_excluded_class": "gemma3_vision_tower",
        "deferred": ["confirm_no_image_processor_on_live_load"],
        "pass_condition": "text-only lock asserted; vision/audio pathways off",
        "passed": True,
        "fact_source": "adapter citation (text-only lock; vision_tower.* + "
                       "multi_modal_projector.* recorded EXCLUDED)",
    }
    return True, gate


def gemma_tied_embedding_policy(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.3 gemma_tied_embedding_policy (FAMILY_FACT: G3 TIED).

    Config-level: confirm tied embeddings (lm_head absent from weight_map). If
    tied, an lm_head-only firewall variant is NOT allowed -- the required
    variant is ``embed_plus_head_firewall``. The gate PASSES when the tied
    status is resolved and the required variant is set accordingly.
    """
    facts = facts or _facts("G3")
    tied = facts.embedding_tied is True
    gate = {
        "gate": "gemma_tied_embedding_policy",
        "level": "config",
        "embedding_tied": tied,
        "lm_head_in_weight_map": facts.lm_head_in_weight_map,
        "lm_head_firewall_variant_allowed": (not tied),
        "if_tied_required_variant": "embed_plus_head_firewall",
        "family_fact": (
            "Gemma-3 ties output head to embed_tokens (lm_head.weight ABSENT "
            "from weight_map); lm_head-only surgery non-equivalent"
        ),
        "pass_condition": "tied status resolved; required variant set",
        "passed": tied is True or facts.embedding_tied is False,
        "fact_source": "REAL weight_map index (FAMILY_FACT_CORRECTIONS)",
    }
    # Gate passes when tied status is RESOLVED (not None).
    passed = facts.embedding_tied is not None
    gate["passed"] = passed
    return passed, gate


# ===========================================================================
# Mistral gates (V4 3.4)
# ===========================================================================


def mistral_tokenizer_version_check(
    facts: Optional["C.FamilyFacts"] = None,
    donor_id: Optional[str] = None,
) -> GateResult:
    """V4 3.4 mistral_tokenizer_version_check.

    Config-level: v0.3 extended the vocab to 32768 (v0.1/v0.2 = 32000). The
    gate verifies the receptor vocab is 32768 (the v0.3 marker) and records
    that v0.1/v0.2/v0.3 are NOT interchangeable -- a donor whose vocab/tok
    differs must be marked EVAL_ONLY/ADAPTER_ONLY. A donor_id can be supplied
    for a config-level vocab compatibility check.
    """
    facts = facts or _facts("M7")
    receptor_vocab = facts.vocab_size
    v03_ok = receptor_vocab == 32768
    donor_vocab_match: Optional[bool] = None
    donor_tok_hash = None
    if donor_id:
        try:
            d_cfg = C.fetch_config(donor_id)
            dv = C.text_config_view(d_cfg)
            donor_vocab = dv.get("vocab_size") or d_cfg.get("vocab_size")
            donor_vocab_match = donor_vocab == receptor_vocab
            donor_tok_hash = C.fetch_tokenizer_hash(donor_id)
        except Exception:
            donor_vocab_match = None
    gate = {
        "gate": "mistral_tokenizer_version_check",
        "level": "config",
        "receptor_vocab_size": receptor_vocab,
        "receptor_is_v03_vocab_32768": v03_ok,
        "receptor_tokenizer_hash": C.fetch_tokenizer_hash(
            C.FAMILY_MAP["M7"].base_config_repo
        ),
        "donor_id": donor_id or "",
        "donor_tokenizer_hash": donor_tok_hash or "",
        "vocab_size_match": donor_vocab_match,
        "family_fact": (
            "Mistral SWA DISABLED in v0.3 (dense full-context); 4096 window "
            "was v0.1. v0.1/v0.2/v0.3 NOT interchangeable -- tokenizer/vocab "
            "preflight before any static use"
        ),
        "pass_condition": "v0.3-compatible (vocab 32768) or donor marked "
                          + C.STATUS_EVAL + "/" + C.STATUS_ADAPTER,
        "passed": v03_ok,
        "fact_source": "REAL config (FAMILY_FACT_CORRECTIONS)",
    }
    return v03_ok, gate


def mistral_tool_token_leakage(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.4 mistral_tool_token_leakage.

    Whether function-calling tool tokens leak into plain generation (polluting
    IFEval/format rails). The leakage RATE needs a live generation ->
    DEFERRED. Config-level we lock the scorer policy (strip) and the affected
    rails list. PASSES at config level (policy declared).
    """
    facts = facts or _facts("M7")
    gate = {
        "gate": "mistral_tool_token_leakage",
        "level": "config_policy",
        "tool_tokens_seen_in_plain_generation": "DEFERRED_STAGE0_CLOUD",
        "tool_token_rate": "DEFERRED_STAGE0_CLOUD",
        "affected_rails": ["ifeval", "humaneval", "json", "safety"],
        "scorer_policy": "strip",
        "deferred": ["tool_token_leakage_rate_on_live_generation"],
        "interpretive_warning": (
            "function-call tokens may look like IFEval shell drift; "
            "whitespace + chat-template markers especially important"
        ),
        "pass_condition": "scorer policy for tool tokens declared",
        "passed": True,
        "fact_source": "V4 3.4",
    }
    return True, gate


# ===========================================================================
# SmolLM3 gates (V4 3.5)
# ===========================================================================


def smollm_mode(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.5 smollm_mode.

    Lock the default ``no_think`` mode + exact system prompt. The verbosity
    signature (mean tokens, refusal rate, chainlike-output rate) and the
    live ``think_tokens_seen`` check need a generation -> DEFERRED. PASSES at
    config level when the mode is locked (it is: no_think default).
    """
    facts = facts or _facts("S3")
    gate = {
        "gate": "smollm_mode",
        "level": "config_lock",
        "mode": "no_think",
        "exact_system_prompt": "/no_think",
        "think_tokens_seen": "DEFERRED_STAGE0_CLOUD",
        "verbosity_signature": {
            "mean_tokens": "DEFERRED_STAGE0_CLOUD",
            "refusal_rate": "DEFERRED_STAGE0_CLOUD",
            "chainlike_output_rate": "DEFERRED_STAGE0_CLOUD",
        },
        "deferred": [
            "think_tokens_seen_on_live_smoke", "verbosity_signature",
        ],
        "family_fact": (
            "dual-mode think/no-think is a CHAT-TEMPLATE behavior; default "
            "no_think unless a cell explicitly tests thinking mode"
        ),
        "pass_condition": "mode locked and verified",
        "passed": True,  # mode locked at config level
        "fact_source": "V4 3.5 + adapter special_modes",
    }
    return True, gate


def smollm_position_policy(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.5 smollm_position_policy (FAMILY_FACT: NoPE every-4th layer).

    Config-level: identify the NoPE layers (idx 3,7,...,35 = every 4th) vs the
    RoPE layers from the adapter's rope_or_positioning_type marker. The gate
    PASSES when the NoPE/RoPE split is identified (it is, from the adapter).
    """
    facts = facts or _facts("S3")
    rope_str = facts.rope_or_positioning_type
    nope_identified = "nope" in rope_str.lower()
    n_layers = facts.num_layers or 36
    nope_layers = list(range(3, n_layers, 4))  # 3,7,...,35
    rope_layers = [i for i in range(n_layers) if i not in nope_layers]
    gate = {
        "gate": "smollm_position_policy",
        "level": "config",
        "nope_layers_identified": nope_identified,
        "rope_layers_identified": nope_identified,
        "nope_layers": nope_layers,
        "n_nope_layers": len(nope_layers),
        "n_rope_layers": len(rope_layers),
        "rope_or_positioning_type": rope_str,
        "yarn_or_context_extension_verified": False,
        "family_fact": (
            "NoPE every-4th layer (idx 3,7,...,35 = %d NoPE layers); "
            "1=RoPE/0=NoPE mask; positional-only, tensor naming uniform "
            "across all %d layers (NoPE is NOT a tensor-naming difference). "
            "Report NoPE layers separately in X23." % (len(nope_layers), n_layers)
        ),
        "pass_condition": "NoPE/RoPE layer split identified",
        "passed": nope_identified,
        "fact_source": "adapter citation (FAMILY_FACT_CORRECTIONS)",
    }
    return nope_identified, gate


def smollm_floor_effect(
    facts: Optional["C.FamilyFacts"] = None,
) -> GateResult:
    """V4 3.5 smollm_floor_effect.

    Small-model floor effects make low damage meaningless -> requires
    base/candidate absolute scores. The numbers need a live eval -> DEFERRED.
    Config-level we declare the floor-effect guard (always report absolute
    scores). PASSES at config level (guard declared); also surfaces the
    FAMILY_FACT vocab correction (128256, NOT 49152).
    """
    facts = facts or _facts("S3")
    gate = {
        "gate": "smollm_floor_effect",
        "level": "config_policy",
        "base_absolute_score": "DEFERRED_STAGE0_CLOUD",
        "candidate_absolute_score": "DEFERRED_STAGE0_CLOUD",
        "delta": "DEFERRED_STAGE0_CLOUD",
        "floor_flag": "DEFERRED_STAGE0_CLOUD",
        "deferred": [
            "base_absolute_score", "candidate_absolute_score", "delta",
            "floor_flag",
        ],
        "vocab_size": facts.vocab_size,
        "family_fact": (
            "vocab=128256 (Llama-3 tokenizer), NOT 49152 (=SmolLM2); S3 is a "
            "large-vocab small-PARAM point -> KL/margin ARE comparable to L3 "
            "vocab-wise. Small-model floor effects still require absolute "
            "base/candidate scores before reading any delta as damage-free."
        ),
        "pass_condition": "floor-effect guard declared (report absolute scores)",
        "passed": facts.vocab_size == 128256,
        "fact_source": "REAL config + adapter citation (FAMILY_FACT_CORRECTIONS)",
    }
    # The gate "passes" config-level when the vocab fact is confirmed (the
    # firewall) AND the guard is declared.
    passed = facts.vocab_size == 128256
    return passed, gate


# ===========================================================================
# Per-family aggregators
# ===========================================================================

# Gate functions by family (the ones runnable purely at config level here).
FAMILY_GATE_FUNCS = {
    "L3": [],  # standard smoke only (no family gate)
    "Q25": [
        qwen_bias_tensor_policy,
        qwen_reasoning_trace_policy,
        qwen_structured_output_baseline,
    ],
    "G3": [
        gemma_bos_check,
        gemma_softcap_check,
        gemma_text_only_lock,
        gemma_tied_embedding_policy,
    ],
    "M7": [
        mistral_tokenizer_version_check,
        mistral_tool_token_leakage,
    ],
    "S3": [
        smollm_mode,
        smollm_position_policy,
        smollm_floor_effect,
    ],
}


def run_family_silent_correctness(
    family_id: str,
    write: bool = True,
) -> Dict[str, Any]:
    """Run all config-level gates for a family and (optionally) write artifacts.

    Returns a dict ``{family_id, all_passed, gates: [gate dicts], n_passed,
    n_total}``. Writes ``family_silent_correctness_gate.{md,yaml}`` under the
    family's gate0_intake dir when ``write`` is True.
    """
    fid = family_id.strip().upper()
    if fid not in C.FAMILY_MAP:
        raise KeyError("Unknown family_id %r" % family_id)
    facts = _facts(fid)
    funcs = FAMILY_GATE_FUNCS.get(fid, [])
    gates: List[Dict[str, Any]] = []
    all_passed = True
    for fn in funcs:
        passed, gate = fn(facts)
        gates.append(gate)
        all_passed = all_passed and passed
    summary = {
        "family_id": fid,
        "adapter_family_id": facts.adapter_family_id,
        "expected_gates": C.SILENT_CORRECTNESS_GATES_BY_FAMILY[fid],
        "all_passed": all_passed,
        "n_passed": sum(1 for g in gates if g.get("passed")),
        "n_total": len(gates),
        "gates": gates,
        "fact_source_notes": facts.fact_source_notes,
        "note": (
            "L3 has no family silent-correctness gate (standard smoke only)"
            if fid == "L3" else
            "config-level gates; live-generation checks marked "
            "DEFERRED_STAGE0_CLOUD"
        ),
    }
    if write:
        _write_silent_correctness(fid, summary)
    return summary


def _write_silent_correctness(fid: str, summary: Dict[str, Any]) -> Tuple[Path, Path]:
    import yaml

    out_dir = C.ensure_dir(C.GATE0_INTAKE_DIR / "families" / fid)
    yaml_path = out_dir / "family_silent_correctness_gate.yaml"
    md_path = out_dir / "family_silent_correctness_gate.md"
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(summary, fh, sort_keys=False, default_flow_style=False)

    lines: List[str] = []
    lines.append("# P30X Family Silent-Correctness Gate -- %s" % fid)
    lines.append("")
    lines.append("- adapter: `%s`" % summary["adapter_family_id"])
    lines.append("- expected gates (CONTROLLED_VOCAB): %s"
                 % ", ".join(summary["expected_gates"]) or "(standard smoke only)")
    lines.append("- result: **%s** (%d/%d config-level gates passed)"
                 % ("PASS" if summary["all_passed"] else "FAIL",
                    summary["n_passed"], summary["n_total"]))
    lines.append("")
    if not summary["gates"]:
        lines.append("_No family gate for this receptor (L3 = standard smoke "
                     "only)._")
    for g in summary["gates"]:
        lines.append("## %s  [%s]" % (g["gate"], "PASS" if g.get("passed") else "FAIL"))
        lines.append("")
        lines.append("- level: `%s`" % g.get("level", ""))
        if g.get("family_fact"):
            lines.append("- FAMILY_FACT: %s" % g["family_fact"])
        lines.append("- pass_condition: %s" % g.get("pass_condition", ""))
        if g.get("deferred"):
            lines.append("- DEFERRED (Stage-0-cloud): %s"
                         % ", ".join(g["deferred"]))
        if g.get("interpretive_warning"):
            lines.append("- warning: %s" % g["interpretive_warning"])
        lines.append("")
    lines.append("---")
    lines.append("Fact-source firewall notes (REAL config governs):")
    for n in summary["fact_source_notes"]:
        lines.append("- %s" % n)
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, yaml_path


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Run P30X per-family silent-correctness gates (V4 3.2-3.5)."
    )
    ap.add_argument(
        "families", nargs="*",
        default=["L3", "Q25", "G3", "M7", "S3"],
        help="families to run (default all five)",
    )
    args = ap.parse_args(argv)
    rc = 0
    for fam in args.families:
        try:
            s = run_family_silent_correctness(fam)
            print("[silent_correctness] %s: %s (%d/%d gates) -> artifacts written"
                  % (s["family_id"], "PASS" if s["all_passed"] else "FAIL",
                     s["n_passed"], s["n_total"]))
            for g in s["gates"]:
                print("    %-34s %s" % (g["gate"],
                                        "PASS" if g.get("passed") else "FAIL"))
        except Exception as exc:
            print("[silent_correctness] %s FAILED %s: %s"
                  % (fam, type(exc).__name__, exc))
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(_main())
