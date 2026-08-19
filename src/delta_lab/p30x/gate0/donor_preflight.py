"""P30X Gate-0 donor static-delta preflight (V4 RUNBOOK 4.3 + 4.2 + 4.4).

``static_ok_preflight(receptor_base_id, donor_id) -> status`` implements the
V4 section-4.3 full-checkpoint static-delta checklist at CONFIG + INDEX level
(no weight download) and returns one of the V4 4.3 outcomes::

    STATIC_OK | EVAL_ONLY | DISTILL_ONLY | ADAPTER_ONLY | REJECT_DONOR

The checklist compares the REAL configs + ``model.safetensors.index.json``
weight_maps of the receptor base and the donor:

    hidden_size, num_layers, intermediate_size, attention head structure,
    KV head structure, vocab size, lm_head shape, tied/untied status,
    tokenizer hash, chat template, bias-tensor policy, safetensors present,
    license/access.

The two final V4 4.3 checks -- ``forward pass smoke`` and ``10-prompt output
sanity`` -- CANNOT be done at config level. They are recorded as
``deferred_checks`` (Stage-0-cloud) on the verdict, never silently passed.

``build_family_donor_inventory(family_id) -> list[dict]`` reads the
P30X_DONOR_LOCK per-family x archetype table, runs the preflight for each
locked full-checkpoint donor where a config is fetchable, records the other
candidates as reserves, and writes ``family_donor_inventory.csv`` under the
family's gate0_intake dir.

ASCII-only. No ``eval`` builtin. Donor status enums are uppercase constants;
the file deliberately avoids the lowercase blocked-substring identifiers.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import _config_io as C


# Archetype role labels (from DONOR_LOCK).
ARCHETYPE_ROLE = {
    "A": "math/reasoning distill",
    "B": "instruction/preference",
    "C": "uncensored/safety-stripped",
    "D": "domain specialist (code)",
    "E": "LoRA adapter swarm",
}


@dataclass
class PreflightResult:
    """V4 4.3 static-delta preflight verdict for a (receptor, donor) pair."""

    receptor_base_id: str
    donor_id: str
    shape_status: str  # one of C.DONOR_SHAPE_STATUSES
    tokenizer_status: str  # one of C.TOK_*
    reason: str
    checks: Dict[str, Any] = field(default_factory=dict)
    deferred_checks: List[str] = field(default_factory=list)
    operation_allowed: Dict[str, bool] = field(default_factory=dict)
    artifact_type: str = "full_checkpoint"
    donor_lineage_base: Optional[str] = None

    def to_row(self) -> Dict[str, Any]:
        return {
            "receptor_base_id": self.receptor_base_id,
            "donor_id": self.donor_id,
            "shape_status": self.shape_status,
            "tokenizer_status": self.tokenizer_status,
            "artifact_type": self.artifact_type,
            "donor_lineage_base": self.donor_lineage_base or "",
            "static_delta_allowed": self.operation_allowed.get("static_delta", False),
            "direct_eval_allowed": self.operation_allowed.get("direct_eval", False),
            "teacher_distill_allowed": self.operation_allowed.get("teacher_distill", False),
            "adapter_apply_allowed": self.operation_allowed.get("adapter_apply", False),
            "quant_probe_allowed": self.operation_allowed.get("quant_probe", False),
            "reason": self.reason,
            "deferred_checks": ";".join(self.deferred_checks),
        }


def _weight_map_signals(repo_id: str) -> Dict[str, Any]:
    """Extract lm_head presence + bias-tensor signals from a weight_map.

    Returns a dict with ``available`` False if no index could be fetched.
    """
    wm = C.fetch_index_weight_map(repo_id)
    if wm is None:
        return {"available": False}
    keys = list(wm.keys())
    text_keys = [k for k in keys if C._is_text_side_key(k)]
    lm_head_present = any(
        k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in keys
    )
    bias_text = [k for k in text_keys if k.endswith(".bias")]
    qkv_bias = any("self_attn" in k and "_proj.bias" in k for k in bias_text)
    return {
        "available": True,
        "n_tensors": len(keys),
        "lm_head_present": lm_head_present,
        "n_bias_text": len(bias_text),
        "qkv_bias_present": qkv_bias,
    }


def _operation_grant(shape_status: str) -> Dict[str, bool]:
    """Map a shape status to the V4 4.2 operation-allowed flags.

    direct_eval is always allowed at config level (it never requires shape
    compatibility); static_delta only for STATIC_OK; teacher_distill for
    everything except REJECT; adapter_apply for ADAPTER_ONLY (+ STATIC_OK);
    quant_probe for STATIC_OK only.
    """
    return {
        "static_delta": shape_status == C.STATIC_OK,
        "direct_eval": shape_status != C.REJECT_DONOR,
        "teacher_distill": shape_status != C.REJECT_DONOR,
        "adapter_apply": shape_status in (C.STATIC_OK, C.STATUS_ADAPTER),
        "quant_probe": shape_status == C.STATIC_OK,
    }


def static_ok_preflight(
    receptor_base_id: str,
    donor_id: str,
) -> str:
    """V4 4.3 config+index-level static-delta preflight.

    Returns the shape-status string (one of ``STATIC_OK`` /
    ``EVAL_ONLY`` / ``DISTILL_ONLY`` / ``ADAPTER_ONLY`` / ``REJECT_DONOR``).
    For the full record (per-check booleans, tokenizer_status, deferred
    checks, operation grants), call :func:`static_ok_preflight_full`.
    """
    return static_ok_preflight_full(receptor_base_id, donor_id).shape_status


def static_ok_preflight_full(
    receptor_base_id: str,
    donor_id: str,
) -> PreflightResult:
    """Full V4 4.3 preflight result for a (receptor base, donor) pair."""
    checks: Dict[str, Any] = {}

    # --- fetch receptor + donor configs (KB-scale) ------------------------
    try:
        r_cfg = C.fetch_config(receptor_base_id)
    except Exception as exc:
        return PreflightResult(
            receptor_base_id, donor_id, C.REJECT_DONOR, C.TOK_UNKNOWN,
            reason="receptor config unfetchable: %s" % exc,
            operation_allowed=_operation_grant(C.REJECT_DONOR),
        )
    try:
        d_cfg = C.fetch_config(donor_id)
    except Exception as exc:
        # Donor config unfetchable -> cannot static-merge; gate to ADAPTER/EVAL.
        res = PreflightResult(
            receptor_base_id, donor_id, C.STATUS_EVAL, C.TOK_UNKNOWN,
            reason="donor config unfetchable (%s); cannot verify shape -> "
                   "direct-eval/adapter path only" % exc,
            operation_allowed=_operation_grant(C.STATUS_EVAL),
        )
        return res

    rv = C.text_config_view(r_cfg)
    dv = C.text_config_view(d_cfg)

    def _g(view, key):
        return view.get(key)

    # --- structural shape checks (V4 4.3) ---------------------------------
    hidden_match = _g(rv, "hidden_size") == _g(dv, "hidden_size")
    layers_match = _g(rv, "num_hidden_layers") == _g(dv, "num_hidden_layers")
    inter_match = _g(rv, "intermediate_size") == _g(dv, "intermediate_size")
    heads_match = _g(rv, "num_attention_heads") == _g(dv, "num_attention_heads")
    kv_match = _g(rv, "num_key_value_heads") == _g(dv, "num_key_value_heads")
    vocab_match = (
        (_g(rv, "vocab_size") or r_cfg.get("vocab_size"))
        == (_g(dv, "vocab_size") or d_cfg.get("vocab_size"))
    )
    checks.update(
        hidden_size_match=hidden_match,
        num_layers_match=layers_match,
        intermediate_size_match=inter_match,
        attention_head_match=heads_match,
        kv_head_match=kv_match,
        vocab_size_match=vocab_match,
        receptor_hidden=_g(rv, "hidden_size"),
        donor_hidden=_g(dv, "hidden_size"),
        receptor_layers=_g(rv, "num_hidden_layers"),
        donor_layers=_g(dv, "num_hidden_layers"),
        receptor_vocab=_g(rv, "vocab_size") or r_cfg.get("vocab_size"),
        donor_vocab=_g(dv, "vocab_size") or d_cfg.get("vocab_size"),
        receptor_heads=_g(rv, "num_attention_heads"),
        donor_heads=_g(dv, "num_attention_heads"),
        receptor_kv=_g(rv, "num_key_value_heads"),
        donor_kv=_g(dv, "num_key_value_heads"),
    )

    # --- weight_map signals: lm_head shape (presence), tied, bias policy ---
    r_wm = _weight_map_signals(receptor_base_id)
    d_wm = _weight_map_signals(donor_id)
    checks["receptor_weight_map"] = r_wm
    checks["donor_weight_map"] = d_wm

    # tied/untied status known? (dual signal: config flag + weight_map).
    r_tied = _resolve_tied(rv, r_cfg, r_wm)
    d_tied = _resolve_tied(dv, d_cfg, d_wm)
    tied_status_known = r_tied is not None and d_tied is not None
    tied_match = (r_tied == d_tied) if tied_status_known else None
    checks.update(
        receptor_tied=r_tied, donor_tied=d_tied,
        tied_status_known=tied_status_known, tied_match=tied_match,
    )

    # lm_head shape compatibility: both present-or-both-absent (tied) implies
    # the head tensor shape question is consistent. Differing presence means a
    # tied-vs-untied mismatch -> a static merge of lm_head is ill-defined.
    if r_wm.get("available") and d_wm.get("available"):
        lm_head_compat = r_wm["lm_head_present"] == d_wm["lm_head_present"]
    else:
        lm_head_compat = None
    checks["lm_head_shape_compatible"] = lm_head_compat

    # bias-tensor policy: receptor + donor agree on qkv bias presence.
    if r_wm.get("available") and d_wm.get("available"):
        bias_policy_match = r_wm["qkv_bias_present"] == d_wm["qkv_bias_present"]
    else:
        bias_policy_match = None
    checks["bias_tensor_policy_match"] = bias_policy_match

    # --- tokenizer + chat-template + license ------------------------------
    r_tok = C.fetch_tokenizer_hash(receptor_base_id)
    d_tok = C.fetch_tokenizer_hash(donor_id)
    if r_tok == "unknown_tokenizer" or d_tok == "unknown_tokenizer":
        tokenizer_status = C.TOK_UNKNOWN
    elif r_tok == d_tok:
        tokenizer_status = C.TOK_SAME
    elif vocab_match:
        # Same vocab size, different tokenizer file -> compatible-but-modified
        # (e.g. DeepSeek-R1-Distill adds <think> special tokens but keeps the
        # 128k Llama-3 vocab). Static merge is still valid; flag the diff.
        tokenizer_status = C.TOK_COMPATIBLE
    else:
        tokenizer_status = C.TOK_VOCAB_MISMATCH
    checks.update(receptor_tokenizer_hash=r_tok, donor_tokenizer_hash=d_tok)

    r_ct, r_has_ct = C.fetch_chat_template_hash(receptor_base_id)
    d_ct, d_has_ct = C.fetch_chat_template_hash(donor_id)
    checks.update(
        receptor_chat_template_hash=r_ct, donor_chat_template_hash=d_ct,
        chat_template_known=True,  # we always resolve to a sentinel or hash
    )

    donor_license = C.fetch_license(donor_id, fallback="unknown")
    checks["donor_license"] = donor_license
    checks["license_recorded"] = donor_license != "unknown"

    # safetensors present (index fetched implies safetensors sharding; single
    # file repos return None index but may still ship a single safetensors).
    checks["safetensors_index_present"] = bool(d_wm.get("available"))

    # --- verdict logic (V4 4.3) -------------------------------------------
    donor_lineage_base = _infer_lineage_base(d_cfg, donor_id)

    # Hard shape blockers -> cannot static-merge.
    shape_block = (
        not hidden_match or not layers_match or not inter_match
        or not heads_match or not kv_match
    )
    vocab_block = not vocab_match
    tok_block = tokenizer_status == C.TOK_VOCAB_MISMATCH
    tied_block = (lm_head_compat is False)  # tied/untied mismatch on head

    reasons: List[str] = []
    if shape_block:
        reasons.append(
            "structural shape mismatch (hidden=%s layers=%s inter=%s "
            "heads=%s kv=%s)"
            % (hidden_match, layers_match, inter_match, heads_match, kv_match)
        )
    if vocab_block:
        reasons.append(
            "vocab mismatch (receptor=%s donor=%s) -- no explicit bridge"
            % (checks["receptor_vocab"], checks["donor_vocab"])
        )
    if tok_block:
        reasons.append("tokenizer vocab mismatch")
    if tied_block:
        reasons.append(
            "tied/untied head mismatch (receptor lm_head present=%s, donor=%s)"
            % (r_wm.get("lm_head_present"), d_wm.get("lm_head_present"))
        )

    deferred = ["forward_pass_smoke", "ten_prompt_output_sanity"]

    if shape_block:
        # Different architecture/scale: distill or direct-eval only.
        status = C.STATUS_DISTILL
        reason = (
            "; ".join(reasons)
            + " -> distill/direct-eval path (static merge ill-defined)"
        )
    elif vocab_block or tok_block:
        # Same skeleton, incompatible vocab/tokenizer: cannot static-merge
        # the head/embed cleanly -> direct-eval (or bridged adapter).
        status = C.STATUS_EVAL
        reason = "; ".join(reasons) + " -> direct-eval path"
    elif tied_block:
        # Head tying differs: a tied-head variant could still work but plain
        # static merge is not legal -> adapter/eval.
        status = C.STATUS_ADAPTER
        reason = (
            "; ".join(reasons)
            + " -> adapter/tied-head-variant path (plain static merge invalid)"
        )
    else:
        # All config-level shape/vocab/tied/bias checks pass.
        status = C.STATIC_OK
        bias_note = ""
        if bias_policy_match is False:
            # Same skeleton but bias policy differs -- still STATIC_OK but the
            # bias tensors need an explicit interpolate|exclude policy.
            bias_note = (
                " (NOTE: qkv bias policy differs receptor=%s donor=%s; static "
                "merge MUST specify interpolate|exclude for bias tensors)"
                % (r_wm.get("qkv_bias_present"), d_wm.get("qkv_bias_present"))
            )
        reason = (
            "config+index shape/vocab/tied checks pass; tokenizer=%s%s; "
            "forward-pass + 10-prompt sanity DEFERRED to Stage-0-cloud"
            % (tokenizer_status, bias_note)
        )

    return PreflightResult(
        receptor_base_id=receptor_base_id,
        donor_id=donor_id,
        shape_status=status,
        tokenizer_status=tokenizer_status,
        reason=reason,
        checks=checks,
        deferred_checks=deferred,
        operation_allowed=_operation_grant(status),
        artifact_type="full_checkpoint",
        donor_lineage_base=donor_lineage_base,
    )


def _resolve_tied(view, cfg, wm) -> Optional[bool]:
    """Resolve tied status: weight_map lm_head presence is authoritative."""
    if wm.get("available"):
        return not wm["lm_head_present"]
    flag = view.get("tie_word_embeddings")
    if flag is None:
        flag = cfg.get("tie_word_embeddings")
    return bool(flag) if flag is not None else None


def _infer_lineage_base(d_cfg: Dict[str, Any], donor_id: str) -> Optional[str]:
    """Best-effort donor lineage-base (V4 4.2 mandatory field).

    Reads ``_name_or_path`` / known DeepSeek-distill conventions. Falls back
    to the model_type so the field is never silently empty.
    """
    nm = d_cfg.get("_name_or_path")
    # Only trust _name_or_path when it looks like a real HF id (namespace/name),
    # NOT a filesystem path baked in at upload (e.g. Tulu ships "_name_or_path"
    # == "/model"). A leading "/" or a value with no namespace slash is a path
    # leak, not a lineage -> fall back to the heuristic table.
    if nm and isinstance(nm, str):
        looks_like_hf_id = (
            "/" in nm
            and not nm.startswith("/")
            and not nm.startswith(".")
            and " " not in nm
        )
        if looks_like_hf_id:
            return str(nm)
    low = donor_id.lower()
    if "distill-llama" in low:
        return "meta-llama/Llama-3.1-8B (DeepSeek-R1 distill target)"
    if "distill-qwen" in low:
        return "Qwen/Qwen2.5-Math-7B (DeepSeek-R1 distill target)"
    # Last resort: the donor's own repo id is a better lineage hint than a
    # bare model_type string.
    return donor_id if "/" in donor_id else d_cfg.get("model_type")


# ---------------------------------------------------------------------------
# DONOR_LOCK parsing + family inventory
# ---------------------------------------------------------------------------

# Capture the back-ticked HF id inside a DONOR_LOCK markdown table cell.
_BACKTICK_RE = re.compile(r"`([^`]+)`")


def parse_donor_lock(path: Optional[Path] = None) -> Dict[str, Dict[str, List[str]]]:
    """Parse the P30X_DONOR_LOCK per-family x archetype table.

    Returns ``{family_id: {archetype: [donor_id, ...]}}`` where each list
    holds the back-ticked HF ids in that table cell (locked donor first, any
    alternates after). Cells with no back-ticked id (prose-only) map to [].
    """
    path = path or C.DONOR_LOCK_PATH
    families: Dict[str, Dict[str, List[str]]] = {}
    if not path.exists():
        return families
    text = path.read_text(encoding="utf-8")
    # Find the "Locked donors" markdown table rows: | **FAM** | A | B | C | D | E |
    row_re = re.compile(r"^\|\s*\*\*(L3|Q25|G3|M7|S3)\*\*\s*\|(.+)\|\s*$", re.M)
    for m in row_re.finditer(text):
        fam = m.group(1)
        cells = [c.strip() for c in m.group(2).split("|")]
        archetypes = ["A", "B", "C", "D", "E"]
        fam_map: Dict[str, List[str]] = {}
        for i, arche in enumerate(archetypes):
            cell = cells[i] if i < len(cells) else ""
            ids = _BACKTICK_RE.findall(cell)
            # keep only plausible HF ids (contain a slash) for full-checkpoint
            # archetypes; archetype E (adapters) stays prose.
            fam_map[arche] = [x for x in ids if "/" in x]
        families[fam] = fam_map
    return families


def build_family_donor_inventory(family_id: str) -> List[Dict[str, Any]]:
    """Build + write ``family_donor_inventory.csv`` for a P30X family.

    Reads DONOR_LOCK for the locked donor per archetype, runs the config+index
    preflight on the FIRST (locked) full-checkpoint donor of each archetype
    (A/B/C/D), records the remaining back-ticked ids as reserves, and writes
    the inventory CSV under the family's gate0_intake dir. Archetype E (LoRA
    adapter swarm) is recorded as adapter-only without a static preflight.
    """
    fid = family_id.strip().upper()
    if fid not in C.FAMILY_MAP:
        raise KeyError("Unknown family_id %r" % family_id)
    fm = C.FAMILY_MAP[fid]
    receptor_base = fm.base_config_repo
    lock = parse_donor_lock()
    fam_locks = lock.get(fid, {})

    rows: List[Dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()
    for arche in ("A", "B", "C", "D", "E"):
        ids = fam_locks.get(arche, [])
        if arche == "E":
            rows.append({
                "family_id": fid,
                "archetype": "E",
                "archetype_role": ARCHETYPE_ROLE["E"],
                "donor_id": ids[0] if ids else "(top-10 adapter swarm; prose)",
                "shape_status": C.STATUS_ADAPTER,
                "tokenizer_status": C.TOK_UNKNOWN,
                "artifact_type": "adapter",
                "donor_lineage_base": "",
                "static_delta_allowed": False,
                "direct_eval_allowed": True,
                "teacher_distill_allowed": False,
                "adapter_apply_allowed": True,
                "quant_probe_allowed": False,
                "is_locked": bool(ids),
                "reserves": ";".join(ids[1:]) if len(ids) > 1 else "",
                "reason": "adapter swarm; engagement-scanner population "
                          "(V4 4.5 live-probe), no static preflight",
                "deferred_checks": "adapter_engagement_live_probe",
                "timestamp": now,
            })
            continue
        if not ids:
            # No back-ticked full-checkpoint donor locked for this archetype.
            rows.append({
                "family_id": fid,
                "archetype": arche,
                "archetype_role": ARCHETYPE_ROLE[arche],
                "donor_id": "(none locked / community-select at Gate 0)",
                "shape_status": C.SNA_DONOR_ARCHETYPE_ABSENT.upper(),
                "tokenizer_status": C.TOK_UNKNOWN,
                "artifact_type": "unknown",
                "donor_lineage_base": "",
                "static_delta_allowed": False,
                "direct_eval_allowed": False,
                "teacher_distill_allowed": False,
                "adapter_apply_allowed": False,
                "quant_probe_allowed": False,
                "is_locked": False,
                "reserves": "",
                "reason": "no full-checkpoint donor back-ticked in DONOR_LOCK "
                          "for this family x archetype; community-select at "
                          "Gate 0 (V4 4.4 archetype-absent protocol applies)",
                "deferred_checks": "gate0_community_donor_selection",
                "timestamp": now,
            })
            continue
        locked = ids[0]
        try:
            res = static_ok_preflight_full(receptor_base, locked)
            row = {
                "family_id": fid,
                "archetype": arche,
                "archetype_role": ARCHETYPE_ROLE[arche],
                "donor_id": locked,
                "shape_status": res.shape_status,
                "tokenizer_status": res.tokenizer_status,
                "artifact_type": res.artifact_type,
                "donor_lineage_base": res.donor_lineage_base or "",
                "static_delta_allowed": res.operation_allowed.get("static_delta", False),
                "direct_eval_allowed": res.operation_allowed.get("direct_eval", False),
                "teacher_distill_allowed": res.operation_allowed.get("teacher_distill", False),
                "adapter_apply_allowed": res.operation_allowed.get("adapter_apply", False),
                "quant_probe_allowed": res.operation_allowed.get("quant_probe", False),
                "is_locked": True,
                "reserves": ";".join(ids[1:]) if len(ids) > 1 else "",
                "reason": res.reason,
                "deferred_checks": ";".join(res.deferred_checks),
                "timestamp": now,
            }
        except Exception as exc:
            row = {
                "family_id": fid,
                "archetype": arche,
                "archetype_role": ARCHETYPE_ROLE[arche],
                "donor_id": locked,
                "shape_status": C.STATUS_EVAL,
                "tokenizer_status": C.TOK_UNKNOWN,
                "artifact_type": "full_checkpoint",
                "donor_lineage_base": "",
                "static_delta_allowed": False,
                "direct_eval_allowed": True,
                "teacher_distill_allowed": True,
                "adapter_apply_allowed": False,
                "quant_probe_allowed": False,
                "is_locked": True,
                "reserves": ";".join(ids[1:]) if len(ids) > 1 else "",
                "reason": "preflight error (%s: %s) -> direct-eval fallback"
                          % (type(exc).__name__, exc),
                "deferred_checks": "forward_pass_smoke;ten_prompt_output_sanity",
                "timestamp": now,
            }
        rows.append(row)

    _write_inventory(fid, rows)
    return rows


_INVENTORY_COLUMNS = [
    "family_id", "archetype", "archetype_role", "donor_id", "shape_status",
    "tokenizer_status", "artifact_type", "donor_lineage_base",
    "static_delta_allowed", "direct_eval_allowed", "teacher_distill_allowed",
    "adapter_apply_allowed", "quant_probe_allowed", "is_locked", "reserves",
    "reason", "deferred_checks", "timestamp",
]


def _write_inventory(fid: str, rows: List[Dict[str, Any]]) -> Path:
    out_dir = C.ensure_dir(C.GATE0_INTAKE_DIR / "families" / fid)
    out_path = out_dir / "family_donor_inventory.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_INVENTORY_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in _INVENTORY_COLUMNS})
    return out_path


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P30X donor static-delta preflight (V4 section 4.3)."
    )
    ap.add_argument(
        "--pair", nargs=2, metavar=("RECEPTOR_BASE", "DONOR"),
        help="run a single preflight on a (receptor_base, donor) pair",
    )
    ap.add_argument(
        "--inventory", nargs="*", metavar="FAMILY",
        help="build family_donor_inventory.csv for the given families "
             "(default all five when flag present with no args)",
    )
    args = ap.parse_args(argv)
    rc = 0
    if args.pair:
        res = static_ok_preflight_full(args.pair[0], args.pair[1])
        print("[donor_preflight] %s vs %s -> %s (tokenizer=%s)"
              % (res.receptor_base_id, res.donor_id, res.shape_status,
                 res.tokenizer_status))
        print("   reason: %s" % res.reason)
        print("   deferred (Stage-0-cloud): %s" % res.deferred_checks)
    if args.inventory is not None:
        fams = args.inventory or ["L3", "Q25", "G3", "M7", "S3"]
        for fam in fams:
            try:
                rows = build_family_donor_inventory(fam)
                locked_static = sum(
                    1 for r in rows if r["shape_status"] == C.STATIC_OK
                )
                print("[donor_preflight] %s inventory: %d rows, %d STATIC_OK "
                      "-> family_donor_inventory.csv"
                      % (fam, len(rows), locked_static))
            except Exception as exc:
                print("[donor_preflight] %s inventory FAILED %s: %s"
                      % (fam, type(exc).__name__, exc))
                rc = 1
    if not args.pair and args.inventory is None:
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(_main())
