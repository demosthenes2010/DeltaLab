"""P30X Gate-0 family intake (V4 RUNBOOK 4.1).

``build_family_intake_card(family_id) -> dict`` emits the V4 section-4.1
family-intake packet for a receptor family (L3 | Q25 | G3 | M7 | S3), built
from the REAL fetched ``config.json`` + ``model.safetensors.index.json`` and
the ``delta_lab.model_family`` adapter. The structural facts come through
``_config_io.build_family_facts`` which encodes the FAMILY_FACT_CORRECTIONS
firewall (real config governs; adapter citation fills config-deferred fields).

The card is written to::

    runs/phase30x_cross_receptor_canon/gate0_intake/families/<FAM>/family_intake_card.yaml

ASCII-only. No ``eval`` builtin. No lowercase blocked-substring identifiers.

NOTE on Hub access: config + index fetches are KB-scale (configs ~1KB,
index files 23-88KB). No weights are downloaded. Gated meta-llama repos are
fetched via the ungated unsloth mirror (see ``_config_io.FAMILY_MAP``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

from . import _config_io as C


def build_family_intake_card(family_id: str) -> Dict[str, Any]:
    """Build the V4 section-4.1 family-intake packet for ``family_id``.

    Parameters
    ----------
    family_id
        One of ``L3``, ``Q25``, ``G3``, ``M7``, ``S3`` (case-insensitive).

    Returns
    -------
    dict
        The intake packet (also written to the family's intake-card YAML).
    """
    fid = family_id.strip().upper()
    if fid not in C.FAMILY_MAP:
        raise KeyError(
            "Unknown P30X family_id %r; valid: %s"
            % (family_id, sorted(C.FAMILY_MAP))
        )
    fm = C.FAMILY_MAP[fid]
    facts = C.build_family_facts(fid)

    # Chat-template + tokenizer hashes (instruct lane = the one with a template;
    # base lane often ships none -> "no_chat_template" sentinel).
    ct_hash_instruct, has_ct_instruct = C.fetch_chat_template_hash(
        fm.instruct_config_repo
    )
    ct_hash_base, has_ct_base = C.fetch_chat_template_hash(fm.base_config_repo)
    tok_hash = C.fetch_tokenizer_hash(fm.base_config_repo)

    # License: best-effort Hub fetch, fall back to adapter-known license.
    license_str = C.fetch_license(
        fm.instruct_config_repo,
        fallback=C.KNOWN_LICENSE_BY_FAMILY.get(fid, "unknown"),
    )
    access_gated = fid == "L3" or fid == "G3"  # meta-llama + gemma are gated
    requires_hf_token = fid == "L3" or fid == "G3"

    card: Dict[str, Any] = {
        "family_id": fid,
        "adapter_family_id": fm.adapter_family_id,
        "role": fm.role,
        "base_model": fm.base_canonical,
        "instruct_model": fm.instruct_canonical,
        "base_config_repo_fetched": fm.base_config_repo,
        "instruct_config_repo_fetched": fm.instruct_config_repo,
        "license": license_str,
        "access_gated": access_gated,
        "requires_hf_token": requires_hf_token,
        # Backend support (decoder-only transformers all vLLM/sglang-capable;
        # G3 is multimodal-wrapped -> text-only path only).
        "transformers_min_version": (
            "5.7.0" if fid == "G3" else "4.55.0"
        ),
        "vllm_supported": True,
        "sglang_supported": True,
        "text_only_lock": fid == "G3",
        "special_modes_locked": fm.special_modes,
        # Chat template (CONTROLLED_VOCAB sentinel convention).
        "chat_template_status": (
            "present_instruct_lane" if has_ct_instruct else "no_chat_template"
        ),
        "chat_template_hash": ct_hash_instruct,
        "chat_template_hash_base_lane": ct_hash_base,
        "has_chat_template_base_lane": has_ct_base,
        "tokenizer_family": facts.model_type,
        "tokenizer_hash": tok_hash,
        "vocab_size": facts.vocab_size,
        "embedding_tied": facts.embedding_tied,
        "lm_head_in_weight_map": facts.lm_head_in_weight_map,
        "parameter_count": _approx_param_count(fid),
        "num_layers": facts.num_layers,
        "hidden_size": facts.hidden_size,
        "intermediate_size": facts.intermediate_size,
        "num_attention_heads": facts.num_attention_heads,
        "num_key_value_heads": facts.num_key_value_heads,
        "head_dim": facts.head_dim,
        "attention_architecture": facts.attention_architecture,
        "context_length": facts.context_length,
        "rope_or_positioning_type": facts.rope_or_positioning_type,
        # Special structural facts.
        "has_qkv_bias": facts.has_qkv_bias,
        "n_bias_tensors_text_side": facts.n_bias_tensors_text_side,
        "sliding_window_active": facts.sliding_window_active,
        "attn_logit_softcap": facts.attn_logit_softcap,
        "final_logit_softcap": facts.final_logit_softcap,
        "model_type": facts.model_type,
        "official_model_card_hash": tok_hash,  # proxy; no card download here
        "known_backend_risks": _backend_risks(fid, facts),
        # silent_correctness_gates list per CONTROLLED_VOCAB.
        "silent_correctness_gates": C.SILENT_CORRECTNESS_GATES_BY_FAMILY[fid],
        # The FAMILY_FACT_CORRECTIONS firewall trail.
        "fact_source_notes": facts.fact_source_notes,
        "fact_corrections_doc": str(C.FACT_CORRECTIONS_PATH),
    }
    _write_card(fid, card)
    return card


def _approx_param_count(fid: str) -> str:
    """Nominal parameter-count label (from family naming, not weighed)."""
    return {
        "L3": "8B", "Q25": "7B", "G3": "4B", "M7": "7B", "S3": "3B",
    }.get(fid, "unknown")


def _backend_risks(fid: str, facts: "C.FamilyFacts") -> list:
    """Family-specific backend risks the operator must watch (V4 3.x)."""
    risks = []
    if fid == "Q25":
        risks.append(
            "qkv bias tensors present (q/k/v); any static merge MUST "
            "interpolate or explicitly exclude bias, never silently drop"
        )
        risks.append(
            "DeepSeek-Qwen donors may emit <think> traces; scorers must "
            "strip or classify before scoring"
        )
    if fid == "G3":
        risks.append(
            "Gemma-3 REMOVED logit softcapping (was in Gemma-2); confirm "
            "backend does not re-introduce softcap before logit comparisons"
        )
        risks.append(
            "tied embeddings (lm_head shares embed_tokens); lm_head-only "
            "surgery is non-equivalent -> requires embed+head firewall variant"
        )
        risks.append(
            "multimodal Gemma3ForConditionalGeneration wrapper; text-only "
            "lock -> no image_processor / vision tokens / multimodal template"
        )
        risks.append(
            "local/global attention alternation (5:1) + post-norm sandwich; "
            "X23 layer geometry must be reported architecture-aware"
        )
    if fid == "M7":
        risks.append(
            "FAMILY_FACT: SWA DISABLED in v0.3 (sliding_window=null); the "
            "4096 window was v0.1. NEVER attribute M7 behavior to SWA"
        )
        risks.append(
            "function-calling tool tokens can pollute IFEval/format rails; "
            "scorer policy strip|classify|invalid"
        )
        risks.append(
            "v0.1/v0.2/v0.3 NOT interchangeable; adapters trained on older "
            "versions may load on v0.3 and still be invalid"
        )
    if fid == "S3":
        risks.append(
            "FAMILY_FACT: TIED embeddings (lm_head ABSENT from weight_map); "
            "first tied family -- X22 head surgery MUST use TIED_HEAD_VARIANT"
        )
        risks.append(
            "FAMILY_FACT: vocab=128256 (Llama-3 tokenizer), NOT 49152 "
            "(SmolLM2); KL/margin comparable to L3 vocab-wise"
        )
        risks.append(
            "NoPE every-4th layer (idx 3,7,...,35); report NoPE layers "
            "separately from RoPE in X23; positional-only, tensors uniform"
        )
        risks.append(
            "small-model floor effects can make low damage meaningless; "
            "always report base/candidate absolute scores"
        )
    if fid == "L3":
        risks.append(
            "reference anchor; historical DS/Tulu/OM2 results are PRIORS "
            "not features -- do not let old labels leak into new features"
        )
    return risks


def _write_card(fid: str, card: Dict[str, Any]) -> Path:
    """Write the intake card YAML under the family's gate0_intake dir."""
    import yaml

    out_dir = C.ensure_dir(
        C.GATE0_INTAKE_DIR / "families" / fid
    )
    out_path = out_dir / "family_intake_card.yaml"
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(card, fh, sort_keys=False, default_flow_style=False)
    return out_path


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Build P30X family intake card(s) (V4 section 4.1)."
    )
    ap.add_argument(
        "families",
        nargs="*",
        default=["L3", "Q25", "G3", "M7", "S3"],
        help="family ids to build (default: all five)",
    )
    args = ap.parse_args(argv)
    rc = 0
    for fam in args.families:
        try:
            card = build_family_intake_card(fam)
            print(
                "[family_intake] %s: L=%s H=%s heads=%s/%s vocab=%s tied=%s "
                "attn=%s SWA=%s softcap=%s/%s gates=%d -> card written"
                % (
                    card["family_id"], card["num_layers"], card["hidden_size"],
                    card["num_attention_heads"], card["num_key_value_heads"],
                    card["vocab_size"], card["embedding_tied"],
                    card["attention_architecture"], card["sliding_window_active"],
                    card["attn_logit_softcap"], card["final_logit_softcap"],
                    len(card["silent_correctness_gates"]),
                )
            )
        except Exception as exc:  # pragma: no cover - CLI convenience
            print("[family_intake] %s: FAILED %s: %s"
                  % (fam, type(exc).__name__, exc))
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(_main())
