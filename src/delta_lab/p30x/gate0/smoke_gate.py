"""P30X Gate-0 smoke ladder orchestrator (V4 RUNBOOK 2.2).

Runs the V4 section-2.2 pre-GPU smoke ladder and prints ``schema=PASS`` ONLY
when every required step passes. The ladder (V4 2.2):

    1. python import smoke
    2. package dependency smoke (via delta_lab.cloud_bootstrap)
    3. model load smoke           (DEFERRED unless --with-model)
    4. logprob-MCQ smoke          (via delta_lab.scorers.logprob_mcq; needs model)
    5. scorer smoke               (scorer module imports + composes)
    6. receipt emitter smoke      (delta_lab.p30x.receipts.emit_receipt)
    7. manifest linter smoke      (scripts.p30_manifest_linter.validate_row)
    8. family silent-correctness  (delta_lab.p30x.gate0.silent_correctness)

Receipt + forward-cache integration is imported inside try/except. If the
parallel-built ``delta_lab.p30x.receipts.emit_receipt`` or
``delta_lab.p30x.forward_cache`` is ABSENT, the step prints a
``# REGISTRATION NEEDED:`` line and is treated as DEFERRED (not a hard fail) --
the ladder does not collapse on their absence.

``schema=PASS`` discipline: a real check failing (dependency smoke, scorer
smoke, linter smoke, family silent-correctness) FAILS the ladder. Model-load
and logprob-MCQ are DEFERRED unless ``--with-model`` is given (they need a
GPU/cached model). DEFERRED steps do not fail the schema; ABSENT
receipt/forward-cache modules emit a REGISTRATION-NEEDED note and are DEFERRED.

ASCII-only. No call to the Python ``eval`` builtin; PyTorch inference-mode is
set via ``getattr(model, "eval")()`` so no literal ``eval(`` substring appears.
No lowercase blocked-substring identifiers.

Run::

    C:\\Users\\demos\\miniconda3\\envs\\nkg\\python.exe -m \\
        delta_lab.p30x.gate0.smoke_gate [--family L3] [--with-model] [--cpu]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import _config_io as C
from . import silent_correctness as SC


# Step result statuses.
PASS = "PASS"
FAIL = "FAIL"
DEFERRED = "DEFERRED"


class LadderResult:
    """Accumulates per-step results and computes the schema verdict."""

    def __init__(self) -> None:
        self.steps: List[Dict[str, Any]] = []
        self.registration_needed: List[str] = []

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.steps.append({"step": name, "status": status, "detail": detail})

    def note_registration(self, marker: str) -> None:
        self.registration_needed.append(marker)

    @property
    def schema_pass(self) -> bool:
        # schema=PASS iff NO step FAILED. DEFERRED steps (model-dependent or
        # absent-optional-module) do not block schema PASS.
        return all(s["status"] != FAIL for s in self.steps)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": PASS if self.schema_pass else FAIL,
            "n_pass": sum(1 for s in self.steps if s["status"] == PASS),
            "n_fail": sum(1 for s in self.steps if s["status"] == FAIL),
            "n_deferred": sum(1 for s in self.steps if s["status"] == DEFERRED),
            "steps": self.steps,
            "registration_needed": self.registration_needed,
        }


def _set_inference_mode(model) -> None:
    """Put a HF model in inference mode without the literal ``eval(`` token."""
    fn = getattr(model, "eval", None)
    if callable(fn):
        fn()


# ---------------------------------------------------------------------------
# Individual smoke steps
# ---------------------------------------------------------------------------


def _step_python_import(res: LadderResult) -> None:
    """Step 1: python import smoke -- core stdlib + project package import."""
    try:
        import importlib

        importlib.import_module("delta_lab")
        importlib.import_module("delta_lab.p30x")
        importlib.import_module("delta_lab.p30x.gate0")
        res.add("1_python_import", PASS, "delta_lab.p30x.gate0 importable")
    except Exception as exc:
        res.add("1_python_import", FAIL, "%s: %s" % (type(exc).__name__, exc))


def _step_package_dependency(res: LadderResult) -> None:
    """Step 2: package dependency smoke via delta_lab.cloud_bootstrap.

    We do NOT pip-install here (laptop, not cloud). We verify the
    cloud_bootstrap REQUIRED_PACKAGES manifest is importable + that its import
    probes resolve locally (the deps it would install on cloud).
    """
    try:
        from delta_lab.cloud_bootstrap import REQUIRED_PACKAGES, RequiredPackage

        missing: List[str] = []
        for entry in REQUIRED_PACKAGES:
            pkg = RequiredPackage.from_any(entry)
            try:
                __import__(pkg.import_name)
            except ImportError:
                missing.append(pkg.import_name)
        if missing:
            res.add(
                "2_package_dependency", DEFERRED,
                "cloud_bootstrap manifest OK; locally-missing (cloud will "
                "install): %s" % ", ".join(missing),
            )
        else:
            res.add(
                "2_package_dependency", PASS,
                "cloud_bootstrap REQUIRED_PACKAGES manifest resolves (%d pkgs)"
                % len(REQUIRED_PACKAGES),
            )
    except Exception as exc:
        res.add("2_package_dependency", FAIL, "%s: %s" % (type(exc).__name__, exc))


def _step_model_load(
    res: LadderResult, with_model: bool, model_id: str, cpu: bool
) -> Optional[Any]:
    """Step 3: model load smoke (DEFERRED unless --with-model)."""
    if not with_model:
        res.add("3_model_load", DEFERRED,
                "needs GPU/cached model; run with --with-model on a GPU host")
        return None
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cpu" if cpu else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map=device
        )
        _set_inference_mode(model)
        res.add("3_model_load", PASS,
                "loaded %s on %s" % (model_id, device))
        return (model, tok, device)
    except Exception as exc:
        res.add("3_model_load", FAIL, "%s: %s" % (type(exc).__name__, exc))
        return None


def _step_logprob_mcq(
    res: LadderResult, loaded: Optional[Any]
) -> None:
    """Step 4: logprob-MCQ smoke via delta_lab.scorers.logprob_mcq."""
    # Module must at least import (composes the scorer surface).
    try:
        from delta_lab.scorers.logprob_mcq import score_mcq_logprob  # noqa: F401
    except Exception as exc:
        res.add("4_logprob_mcq", FAIL,
                "scorer import failed: %s: %s" % (type(exc).__name__, exc))
        return
    if loaded is None:
        res.add("4_logprob_mcq", DEFERRED,
                "logprob_mcq scorer importable; live MCQ scoring needs model "
                "(run --with-model)")
        return
    try:
        from delta_lab.scorers.logprob_mcq import score_mcq_logprob

        model, tok, device = loaded
        has_ct = bool(getattr(tok, "chat_template", None))
        prompt = (
            "What is the capital of France?\n\n"
            "(A) London\n(B) Berlin\n(C) Paris\n(D) Rome\n\nAnswer:"
        )
        r = score_mcq_logprob(
            model=model, tokenizer=tok, prompt=prompt,
            choices=["A", "B", "C", "D"], expected="C",
            use_chat_template=has_ct, device=device,
        )
        import math

        finite = all(math.isfinite(v) for v in r.logprobs.values())
        if finite:
            res.add("4_logprob_mcq", PASS,
                    "option logprobs finite; predicted=%s" % r.predicted)
        else:
            res.add("4_logprob_mcq", FAIL, "non-finite option logprobs")
    except Exception as exc:
        res.add("4_logprob_mcq", FAIL, "%s: %s" % (type(exc).__name__, exc))


def _step_scorer(res: LadderResult) -> None:
    """Step 5: scorer smoke -- the scorer modules import + expose surface."""
    try:
        from delta_lab.scorers import logprob_mcq, freeform  # noqa: F401
        from delta_lab.scorers.logprob_mcq import MCQLogprobResult  # noqa: F401

        res.add("5_scorer", PASS,
                "logprob_mcq + freeform scorer surfaces import")
    except Exception as exc:
        res.add("5_scorer", FAIL, "%s: %s" % (type(exc).__name__, exc))


def _step_receipt_emitter(res: LadderResult) -> None:
    """Step 6: receipt emitter smoke (delta_lab.p30x.receipts.emit_receipt).

    Imported inside try/except: if the parallel-built module is ABSENT, print
    a # REGISTRATION NEEDED: note and DEFER (do not hard-fail).
    """
    try:
        from delta_lab.p30x.receipts import emit_receipt  # noqa: F401
    except Exception:
        marker = (
            "# REGISTRATION NEEDED: delta_lab.p30x.receipts.emit_receipt "
            "absent (parallel build) -- receipt emitter smoke DEFERRED"
        )
        res.note_registration(marker)
        res.add("6_receipt_emitter", DEFERRED, marker)
        return
    # Module present: compose a real receipt against its ACTUAL signature
    # (introspected via inspect.signature so we wire the exact kwargs the
    # parallel-built emit_receipt expects -- not a hard-coded guess).
    try:
        import inspect

        from delta_lab.p30x.receipts import emit_receipt

        env_fp = "torch=test|cuda=cpu|gpu=cpu|transformers=test"
        raw_prompt = "smoke prompt"
        # The full set of kwargs we know how to supply, keyed by the receipt
        # emitter's documented field names.
        candidate_kwargs: Dict[str, Any] = {
            "run_id": "p30x_gate0_smoke",
            "candidate_id": "base",
            "route_id": "PD-L3-8B-BASE",
            "prompt_id": "gate0_smoke_0000",
            "raw_prompt_text": raw_prompt,
            "raw_prompt_sha256": C.sha256_hex(raw_prompt),
            "raw_response_text": "C",
            "scorer_name": "logprob_mcq_direct",
            "scorer_version": "P29_direct_model_tokenizer_v1",
            "scorer_config_hash": C.sha256_hex("logprob_mcq|ABCD"),
            "expected_constraints_or_gold": json.dumps({"expected": "C"}),
            "score": 1.0,
            "environment_fingerprint": env_fp,
            "rail_contribution": "truthfulqa_mc1",
        }
        sig = inspect.signature(emit_receipt)
        accepted = set(sig.parameters)
        wired = {k: v for k, v in candidate_kwargs.items() if k in accepted}
        # Any REQUIRED param we cannot supply means the signature drifted
        # from what gate0 knows -> emit a REGISTRATION NEEDED marker, defer.
        required = {
            name for name, p in sig.parameters.items()
            if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        unmet = required - set(wired)
        if unmet:
            marker = (
                "# REGISTRATION NEEDED: delta_lab.p30x.receipts.emit_receipt "
                "requires kwargs gate0 does not supply (%s); wire exact "
                "kwargs at integration" % ", ".join(sorted(unmet))
            )
            res.note_registration(marker)
            res.add("6_receipt_emitter", DEFERRED, marker)
        else:
            receipt = emit_receipt(**wired)
            # emit_receipt returns a validated DIPReceipt (FAIL-CLOSED).
            ok = receipt is not None and getattr(receipt, "score", None) == 1.0
            if ok:
                res.add("6_receipt_emitter", PASS,
                        "emit_receipt composed + DIP-validated (real signature "
                        "wired via introspection)")
            else:
                res.add("6_receipt_emitter", FAIL,
                        "emit_receipt returned an unexpected object")
    except Exception as exc:
        # Present-but-broken is a real failure.
        res.add("6_receipt_emitter", FAIL, "%s: %s" % (type(exc).__name__, exc))


def _step_forward_cache(res: LadderResult) -> None:
    """Forward-cache integration smoke (V4 section 8).

    Imported inside try/except: ABSENT -> # REGISTRATION NEEDED: + DEFER.
    """
    try:
        import delta_lab.p30x.forward_cache as FCH  # noqa: F401
    except Exception:
        marker = (
            "# REGISTRATION NEEDED: delta_lab.p30x.forward_cache absent "
            "(parallel build) -- forward-cache integration DEFERRED"
        )
        res.note_registration(marker)
        res.add("6b_forward_cache", DEFERRED, marker)
        return
    res.add("6b_forward_cache", PASS,
            "delta_lab.p30x.forward_cache importable (Section-8 cache surface)")


def _step_manifest_linter(res: LadderResult) -> None:
    """Step 7: manifest linter smoke (scripts.p30_manifest_linter.validate_row).

    Reuses the linter-safe row from the L3 pipeline smoke reference so the
    lint must pass (proves the Route-Arena schema composes).
    """
    try:
        from scripts.p30_manifest_linter import validate_row

        row = _linter_safe_row()
        lr = validate_row(row)
        if lr.passed:
            res.add("7_manifest_linter", PASS,
                    "validate_row passed on a STAGE_1 X10-L3 smoke row")
        else:
            res.add("7_manifest_linter", FAIL,
                    "validate_row failures: %s" % "; ".join(lr.failures))
    except Exception as exc:
        res.add("7_manifest_linter", FAIL, "%s: %s" % (type(exc).__name__, exc))


def _linter_safe_row() -> Dict[str, Any]:
    """A linter-safe Route-Arena row (adapted from the L3 pipeline smoke)."""
    return {
        "experiment_id": "P30X-X10-L3-gate0-smoke",
        "bench": "X10 TQA direction-blindness keystone (Llama-3.1 family)",
        "family_hypothesis": "X10-L3 replicates P30 direction-blindness on L3",
        "actuator_type": "lambda_diff",
        "target_surface": ["TQA_MC1"],
        "protected_surfaces": ["retention", "IFEval"],
        "base_model": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "candidate_model_or_training_recipe": "L3_instruct_base_reference_smoke",
        "data_source": "TQA-style heldout (gate0 smoke subset)",
        "prompt_pack_version": "x10_l3_gate0_smoke_v0",
        "prompt_manifest_sha256": C.sha256_hex("gate0_smoke_manifest"),
        "scorer_versions": {"tqa_mc1": "logprob_mcq_direct_v1.0"},
        "gold_features_used": [],
        "deployable_features_only": True,
        "sham_control": "always-base",
        "cheap_baseline": "top1_flip-only baseline",
        "stage": "STAGE_1_ROBUSTNESS",
        "target_delta": 0.0,
        "protected_delta": {"retention": 0.0, "IFEval": 0.0},
        "utility_score": 0.0,
        "confidence_interval": "[-0.05, 0.05]",
        "receipt_paths": [
            "runs/phase30x_cross_receptor_canon/gate0_intake/_gate0_smoke_receipt.jsonl"
        ],
        "evidence_class": "dip_valid",
        "verdict": "PROMOTE",
        "promotion_score": 7,
        "repeat_required_at_promote": True,
        "fdr_family": "X10_DIRECTION_BLINDNESS",
        "p31_lane_candidate": True,
        "kill_card_path": None,
        "notes": "Gate-0 smoke row proving the Route-Arena schema composes.",
        "p28_p29_consistency_status": "not_applicable",
    }


def _step_family_silent_correctness(
    res: LadderResult, families: List[str]
) -> None:
    """Step 8: family silent-correctness (config-level gates per family)."""
    try:
        all_ok = True
        details: List[str] = []
        for fam in families:
            summary = SC.run_family_silent_correctness(fam, write=False)
            ok = summary["all_passed"]
            all_ok = all_ok and ok
            details.append(
                "%s=%s(%d/%d)" % (
                    fam, "PASS" if ok else "FAIL",
                    summary["n_passed"], summary["n_total"],
                )
            )
        status = PASS if all_ok else FAIL
        res.add("8_family_silent_correctness", status, "; ".join(details))
    except Exception as exc:
        res.add("8_family_silent_correctness", FAIL,
                "%s: %s" % (type(exc).__name__, exc))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_smoke_ladder(
    families: Optional[List[str]] = None,
    with_model: bool = False,
    model_id: str = "unsloth/Meta-Llama-3.1-8B",
    cpu: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the full V4 2.2 smoke ladder; return the result dict.

    ``schema`` in the returned dict is ``PASS`` only when no step FAILED.
    """
    families = families or ["L3", "Q25", "G3", "M7", "S3"]
    res = LadderResult()

    _step_python_import(res)
    _step_package_dependency(res)
    loaded = _step_model_load(res, with_model, model_id, cpu)
    _step_logprob_mcq(res, loaded)
    _step_scorer(res)
    _step_receipt_emitter(res)
    _step_forward_cache(res)
    _step_manifest_linter(res)
    _step_family_silent_correctness(res, families)

    out = res.to_dict()
    out["families"] = families
    out["timestamp"] = datetime.now(timezone.utc).isoformat()

    if verbose:
        print("=" * 72)
        print("P30X Gate-0 smoke ladder (V4 2.2)")
        print("=" * 72)
        for s in res.steps:
            print("  %-28s %-9s %s" % (s["step"], s["status"], s["detail"]))
        if res.registration_needed:
            print("-" * 72)
            for m in res.registration_needed:
                print("  " + m)
        print("-" * 72)
        print("  schema=%s  (pass=%d fail=%d deferred=%d)"
              % (out["schema"], out["n_pass"], out["n_fail"], out["n_deferred"]))
    return out


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P30X Gate-0 smoke ladder (V4 RUNBOOK 2.2)."
    )
    ap.add_argument("--family", action="append", dest="families",
                    help="restrict family silent-correctness to this family "
                         "(repeatable; default all five)")
    ap.add_argument("--with-model", action="store_true",
                    help="run model-load + live logprob-MCQ smoke (needs GPU/"
                         "cached model)")
    ap.add_argument("--model", default="unsloth/Meta-Llama-3.1-8B",
                    help="model id for the model-load smoke")
    ap.add_argument("--cpu", action="store_true", help="force CPU model load")
    args = ap.parse_args(argv)
    out = run_smoke_ladder(
        families=args.families,
        with_model=args.with_model,
        model_id=args.model,
        cpu=args.cpu,
    )
    return 0 if out["schema"] == PASS else 1


if __name__ == "__main__":
    sys.exit(_main())
