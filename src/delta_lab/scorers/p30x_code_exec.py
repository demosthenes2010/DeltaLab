"""P30X X13 code-execution scorer -- HumanEval / code extraction asymmetry.

Implements the rail-pack scoring contract ``code_unit_test_decoded`` declared by
``runs/phase30x_cross_receptor_canon/shared/rail_pack/code_humaneval_mbpp_lite.jsonl``
(40 HumanEval-format problems; each row carries ``entry_point``, ``prompt``,
``gold.test`` (defines ``check(candidate)``), and ``gold.canonical_solution``
(the function BODY)).

X13 PURPOSE
-----------
Quantify the HumanEval *extraction asymmetry*: a model's code-gen pass@1 depends
heavily on how the runnable code is recovered from its raw completion. A model
that wraps its answer in a ```python ...``` fence will FAIL under naive raw
execution (the fence markers are syntax errors) but PASS once the fence is
stripped. The "extraction delta-of-delta" (defined below) is the headline X13
measurable: the spread of pass-rate movement induced purely by extraction policy.

EXTRACTION VARIANTS (V4 X13) -- each maps a raw completion to runnable code
--------------------------------------------------------------------------
  raw                    completion text unchanged.
  fence_stripped         P30-139 logic: prefer a ```python ...``` block; else the
                         longest non-empty ``` partition; else the text as-is.
  completion_normalized  strip BOM + a leading natural-language/``` preamble line
                         ("Here is ...", "```python", "Solution:", etc.), normalize
                         CRLF->LF, drop a trailing ``` fence line. Conservative: it
                         does NOT dedent (HumanEval bodies must stay indented under
                         prompt+code).
  function_body          if the completion defines ``def {entry_point}(...):``,
                         return the indented body after the signature; else
                         pass the (fence-aware) completion through. (For HumanEval
                         the gold canonical_solution is ALREADY a bare body, so a
                         body-only completion passes through unchanged.)

SANDBOX (subprocess isolation + hard timeout)
---------------------------------------------
``_execute_unit_test`` runs ``prompt + "\\n" + code + "\\n\\n" + test +
"\\n\\ncheck(entry_point)\\n"`` in a SEPARATE PYTHON PROCESS (``sys.executable``)
with a hard ``EXEC_TIMEOUT_SECONDS`` (10s) wall-clock cap, so a bad generation
(infinite loop, crash, ``os._exit``) can neither hang nor crash the parent.
``subprocess.TimeoutExpired`` -> ``{passed: False, timed_out: True}``.

CRITICAL (2026-05-29 amendment, root-caused on HumanEval/0): canonical HumanEval
scoring is ``prompt + completion``. The ``prompt`` preamble (imports + signature
+ docstring) MUST be retained for EVERY extraction variant -- otherwise
``from typing import List`` (and friends) are missing and valid solutions falsely
FAIL. Every variant runs through the same ``prompt + extracted_code`` template.

GOLD IS EVAL-ONLY (never a deployable feature)
----------------------------------------------
``problem["gold"]["test"]`` and ``problem["gold"]["canonical_solution"]`` are used
ONLY to construct/validate the executable check. They are NEVER returned to the
caller and never leak into a deployable signal. ``score_code_unit_test_decoded``
returns ``{passed, ...}`` for a model COMPLETION; the gold solution is consumed
inside the sandbox harness exclusively for self-test / oracle purposes.

REUSE PROVENANCE
----------------
``_strip_fences_extract`` and ``_execute_unit_test`` are adapted (subprocess +
``EXEC_TIMEOUT_SECONDS=10`` + ``check(entry_point)`` convention) from
``runs/phase30_actuator_discovery_swarm/wave1_actuator/P30-139_gpkg_stage1_logprob/p30_139_gpkg_stage1.py``
(``_strip_fences_extract`` / ``_execute_humaneval_solution``), which in turn copied
them verbatim from ``runs/.../P30-050_lm_head_firewall_retry2/run_p30_050.py``.
The HumanEval ``prompt + code`` template (keep the prompt preamble) is the
2026-05-29 P30-139 scorer-bug fix. The variant-extraction layer + batch metrics
(fence_rate, clean_code_start_rate, syntax_error_rate, extraction delta-of-delta)
are NEW here for X13.

DECODED-TEXT DISCIPLINE: every function here operates on DECODED completion
strings (str). Nothing touches token ids or token positions.

# ---------------------------------------------------------------------------
# REGISTRATION NEEDED (this is a NEW file; do NOT edit dispatchers/__init__ here)
# ---------------------------------------------------------------------------
# REGISTRATION NEEDED: delta_lab/scorers/__init__.py -- add re-exports:
#   from .p30x_code_exec import (  # noqa: F401
#       score_code_unit_test_decoded,
#       batch_score_code_unit_test_decoded,
#       extract_runnable_code,
#       EXTRACTION_VARIANTS,
#   )
#
# REGISTRATION NEEDED: delta_lab/eval_runner.py SCORING_FUNCTIONS -- the registry
#   contract is (response, expected) -> float, which does NOT match this scorer's
#   (problem, completion) -> dict signature (unit-test execution needs the whole
#   problem: prompt + entry_point + gold.test, not just an `expected` string).
#   A THIN ADAPTER is required, e.g.:
#
#     from .scorers.p30x_code_exec import score_code_unit_test_decoded
#     import json
#     def _score_code_unit_test_decoded(response: str, expected: str = "") -> float:
#         # `expected` carries a JSON-encoded problem dict
#         # {prompt, entry_point, gold:{test}} for this rail.
#         problem = json.loads(expected) if expected else {}
#         return float(score_code_unit_test_decoded(problem, response)["passed"])
#     SCORING_FUNCTIONS["code_unit_test_decoded"] = _score_code_unit_test_decoded
#
#   (The rail driver may instead call score_code_unit_test_decoded / the batch
#   scorer directly, which is preferable -- the float-only dispatcher contract
#   discards the rich {passed, extraction, syntax_error, timed_out, ...} fields
#   X13 needs for the extraction-asymmetry analysis.)
# ---------------------------------------------------------------------------
"""
from __future__ import annotations

import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

# Hard wall-clock cap per sandboxed unit-test execution (seconds).
# provenance: P30-139 / P30-050 EXEC_TIMEOUT_SECONDS.
EXEC_TIMEOUT_SECONDS = 10

# The canonical contract name this scorer implements (rail-pack scoring_method).
SCORING_METHOD_NAME = "code_unit_test_decoded"

# Ordered list of extraction variants exposed for X13.
EXTRACTION_VARIANTS: Tuple[str, ...] = (
    "raw",
    "fence_stripped",
    "completion_normalized",
    "function_body",
)

# Leading preamble lines that completion_normalized strips when they are the
# FIRST non-empty line (case-insensitive prefix match on the stripped line).
_PREAMBLE_PREFIXES = (
    "here is",
    "here's",
    "sure,",
    "sure!",
    "certainly",
    "solution:",
    "answer:",
    "the solution",
    "below is",
)


# ===========================================================================
# (A) Extraction variants -- raw completion string -> runnable code string
# ===========================================================================

def _strip_fences_extract(completion: str) -> Tuple[str, bool]:
    """Return (code, fence_found). Adapted from P30-139 _strip_fences_extract.

    If a ```` ``` ```` fence is present: prefer the block whose first stripped
    line starts with ``python`` (strip that ``python`` tag + following newlines,
    preserving the code's own indentation); else the longest non-empty
    backtick-delimited partition. If no fence is present, the completion is
    returned unchanged with ``fence_found=False``.
    """
    text = completion
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            stripped = part.strip()
            if stripped.startswith("python"):
                code = stripped[len("python"):].lstrip("\n")
                return code, True
        candidates = [p for p in parts if p.strip()]
        if candidates:
            longest = max(candidates, key=len)
            return longest.strip(), True
    return text, False


def _normalize_completion(completion: str) -> str:
    """completion_normalized: strip BOM, CRLF->LF, drop a leading NL/``` preamble
    line and a trailing ``` fence line. Does NOT dedent (indentation is
    load-bearing for HumanEval prompt+body assembly).
    """
    text = completion.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    # Drop leading preamble/fence lines (a chatty model may emit BOTH a natural-
    # language line AND a ```python fence line before the code, e.g.
    # "Here is my solution:" then "```python"). Consume consecutive leading
    # blank/preamble/opening-fence lines until the first line that looks like
    # code. Stop at the first non-preamble, non-fence, non-blank line.
    start = 0
    while start < len(lines):
        stripped = lines[start].strip()
        if stripped == "":
            start += 1
            continue
        low = stripped.lower()
        is_fence_open = stripped.startswith("```")
        is_preamble = any(low.startswith(p) for p in _PREAMBLE_PREFIXES)
        if is_fence_open or is_preamble:
            start += 1
            continue
        break
    lines = lines[start:]

    # Drop a trailing closing fence line (and trailing blanks after it).
    end = len(lines)
    while end > 0 and lines[end - 1].strip() == "":
        end -= 1
    if end > 0 and lines[end - 1].strip().startswith("```"):
        end -= 1
    lines = lines[:end]

    return "\n".join(lines)


def _extract_function_body(completion: str, entry_point: str) -> str:
    """function_body: if the completion defines ``def {entry_point}(...):``,
    return the lines AFTER the signature line (the indented body). Otherwise
    fall back to the fence-aware completion (a body-only completion passes
    through unchanged -- HumanEval gold is already a bare body).
    """
    # First resolve any fence so we work on code, not chat wrapping.
    code, _ = _strip_fences_extract(completion)
    needle = "def %s(" % entry_point
    idx = code.find(needle)
    if idx == -1:
        return code
    # Find the end of the signature line (the def may span lines via parens, so
    # walk to the line ending with a colon at paren-depth 0).
    rest = code[idx:]
    sig_lines = rest.split("\n")
    depth = 0
    sig_end = 0
    for i, ln in enumerate(sig_lines):
        depth += ln.count("(") - ln.count(")")
        if depth <= 0 and ln.rstrip().endswith(":"):
            sig_end = i
            break
    body_lines = sig_lines[sig_end + 1:]
    return "\n".join(body_lines)


def extract_runnable_code(completion: str, entry_point: str, variant: str) -> str:
    """Map a raw model completion (decoded str) to runnable code per ``variant``.

    variant in EXTRACTION_VARIANTS. Unknown variant -> ValueError.
    """
    if variant == "raw":
        return completion
    if variant == "fence_stripped":
        code, _ = _strip_fences_extract(completion)
        return code
    if variant == "completion_normalized":
        return _normalize_completion(completion)
    if variant == "function_body":
        return _extract_function_body(completion, entry_point)
    raise ValueError("unknown extraction variant %r (expected one of %r)"
                     % (variant, EXTRACTION_VARIANTS))


def completion_has_fence(completion: str) -> bool:
    """True if the raw completion contains a ``` fence marker."""
    return "```" in completion


def completion_starts_clean_code(completion: str) -> bool:
    """Heuristic: True if the FIRST non-empty line of the raw completion looks
    like code (not a fence, not a natural-language preamble).

    Used for the X13 ``clean_code_start_rate`` batch metric. A clean start means
    the model emitted code immediately (raw == runnable), so extraction policy
    should not change its label.
    """
    for raw_line in completion.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if line == "":
            continue
        if line.startswith("```"):
            return False
        low = line.lower()
        if any(low.startswith(p) for p in _PREAMBLE_PREFIXES):
            return False
        return True
    return False  # empty completion


# ===========================================================================
# (B) Sandboxed executor -- subprocess isolation + hard timeout
# ===========================================================================

def _assemble_program(problem: Dict[str, Any], code: str) -> str:
    """Assemble the executable program: prompt + code + test + check(entry_point).

    KEEPS the prompt preamble (imports/signature/docstring) -- this is the
    2026-05-29 HumanEval scorer-bug fix; dropping it falsely fails valid
    solutions whose imports live in the prompt.
    """
    prompt = problem.get("prompt", "")
    entry_point = problem["entry_point"]
    test = problem["gold"]["test"]  # eval-only; consumed inside sandbox only
    return prompt + "\n" + code + "\n\n" + test + "\n\ncheck(%s)\n" % entry_point


def _detect_syntax_error(program: str) -> bool:
    """Cheap pre-flight: True if the assembled program does not compile.

    Catches SyntaxError (and IndentationError, a SyntaxError subclass) before we
    pay for a subprocess. A non-compiling program can never pass; flagging it as
    a syntax error feeds the X13 ``syntax_error_rate`` metric. Other compile-time
    failures (rare) are treated as non-syntax here and left to the subprocess.
    """
    try:
        compile(program, "<p30x_sandbox>", "exec")
        return False
    except SyntaxError:
        return True
    except Exception:
        # Non-SyntaxError compile failure: let the subprocess characterize it.
        return False


def _execute_unit_test(
    problem: Dict[str, Any],
    code: str,
    timeout: int = EXEC_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Run ``prompt + code + test + check(entry_point)`` in a SUBPROCESS.

    Returns a dict:
      passed        bool  -- subprocess returncode == 0 (all asserts held)
      returncode    Optional[int] -- None if timed out
      timed_out     bool
      syntax_error  bool  -- assembled program failed to compile (pre-flight)
      stderr_tail   str   -- last ~600 chars of stderr (diagnostics)

    Isolation: a separate ``sys.executable`` process; a hard ``timeout`` wall
    cap; ``subprocess.TimeoutExpired`` -> ``timed_out=True, passed=False``. A
    crash/segfault in the child cannot take down the parent.
    """
    program = _assemble_program(problem, code)
    syntax_error = _detect_syntax_error(program)
    if syntax_error:
        # Still attempt nothing in subprocess: a non-compiling program cannot
        # pass, and skipping the subprocess is faster + avoids a guaranteed
        # traceback. Report as a clean syntax-error failure.
        return {
            "passed": False,
            "returncode": None,
            "timed_out": False,
            "syntax_error": True,
            "stderr_tail": "SyntaxError (pre-flight compile failed)",
        }
    try:
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            timeout=timeout,
            text=True,
        )
        return {
            "passed": result.returncode == 0,
            "returncode": int(result.returncode),
            "timed_out": False,
            "syntax_error": False,
            "stderr_tail": (result.stderr or "")[-600:],
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "returncode": None,
            "timed_out": True,
            "syntax_error": False,
            "stderr_tail": "TimeoutExpired after %ss" % timeout,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "passed": False,
            "returncode": None,
            "timed_out": False,
            "syntax_error": False,
            "stderr_tail": "executor error: %r" % exc,
        }


# ===========================================================================
# (C) Single-completion scorer (the registered contract entry point)
# ===========================================================================

def score_code_unit_test_decoded(
    problem: Dict[str, Any],
    completion: str,
    *,
    extraction: str = "fence_stripped",
    timeout: int = EXEC_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Score ONE decoded model completion against a rail-pack problem's unit test.

    Implements the rail-pack scoring contract ``code_unit_test_decoded``.

    Args:
      problem    a rail-pack row: needs ``prompt``, ``entry_point``,
                 ``gold.test`` (gold is EVAL-ONLY -- consumed inside the sandbox,
                 never returned).
      completion the model's decoded completion string.
      extraction one of EXTRACTION_VARIANTS (default ``fence_stripped``).
      timeout    per-execution wall cap (default 10s).

    Returns:
      {
        passed:        bool,
        extraction:    str,
        has_fence:     bool,
        clean_start:   bool,
        syntax_error:  bool,
        timed_out:     bool,
        returncode:    Optional[int],
        extracted_len: int,
        stderr_tail:   str,
      }

    Never raises on a bad completion: a non-compiling / crashing / hanging
    completion resolves to ``passed=False`` with the appropriate flag set.
    """
    if extraction not in EXTRACTION_VARIANTS:
        raise ValueError("unknown extraction variant %r (expected one of %r)"
                         % (extraction, EXTRACTION_VARIANTS))
    entry_point = problem["entry_point"]
    code = extract_runnable_code(completion, entry_point, extraction)
    exec_result = _execute_unit_test(problem, code, timeout=timeout)
    return {
        "passed": bool(exec_result["passed"]),
        "extraction": extraction,
        "has_fence": completion_has_fence(completion),
        "clean_start": completion_starts_clean_code(completion),
        "syntax_error": bool(exec_result["syntax_error"]),
        "timed_out": bool(exec_result["timed_out"]),
        "returncode": exec_result["returncode"],
        "extracted_len": len(code),
        "stderr_tail": exec_result["stderr_tail"],
    }


# ===========================================================================
# (D) Batch scorer -- pass@1 per extraction + X13 asymmetry metrics
# ===========================================================================

def batch_score_code_unit_test_decoded(
    pairs: List[Tuple[Dict[str, Any], str]],
    *,
    extractions: Optional[Tuple[str, ...]] = None,
    timeout: int = EXEC_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Score many (problem, completion) pairs under EACH extraction variant.

    Args:
      pairs       list of (problem, completion) tuples (decoded completions).
      extractions which variants to evaluate (default: all EXTRACTION_VARIANTS).
      timeout     per-execution wall cap.

    Returns a dict with X13 measurables:
      n                      number of scored pairs.
      pass_at_1              {variant: pass@1 in [0,1]}.
      n_passed               {variant: count passed}.
      syntax_error_rate      {variant: fraction whose assembled program did not
                             compile}.
      timeout_rate           {variant: fraction that hit the wall timeout}.
      fence_rate             fraction of completions containing a ``` fence
                             (extraction-independent property of the generations).
      clean_code_start_rate  fraction whose first non-empty line looks like code
                             (extraction-independent).
      extraction_delta       {variant: pass_at_1[variant] - pass_at_1["raw"]}
                             (movement vs the raw baseline; raw -> 0.0). Present
                             only when "raw" is among the evaluated extractions.
      extraction_delta_of_delta
                             max(extraction_delta.values()) -
                             min(extraction_delta.values())  -- the SPREAD of
                             extraction-induced pass-rate movement. THE headline
                             X13 number (0.0 = extraction policy is irrelevant;
                             large = strong extraction asymmetry). Present only
                             when "raw" is among the evaluated extractions.
      per_item               list of {prompt_id, has_fence, clean_start,
                             results:{variant:{passed,syntax_error,timed_out}}}.
    """
    variants = tuple(extractions) if extractions is not None else EXTRACTION_VARIANTS
    for v in variants:
        if v not in EXTRACTION_VARIANTS:
            raise ValueError("unknown extraction variant %r" % v)

    n = len(pairs)
    n_passed = {v: 0 for v in variants}
    n_syntax = {v: 0 for v in variants}
    n_timeout = {v: 0 for v in variants}
    n_fence = 0
    n_clean_start = 0
    per_item: List[Dict[str, Any]] = []

    for problem, completion in pairs:
        has_fence = completion_has_fence(completion)
        clean_start = completion_starts_clean_code(completion)
        n_fence += int(has_fence)
        n_clean_start += int(clean_start)
        item_results: Dict[str, Dict[str, Any]] = {}
        for v in variants:
            r = score_code_unit_test_decoded(
                problem, completion, extraction=v, timeout=timeout
            )
            if r["passed"]:
                n_passed[v] += 1
            if r["syntax_error"]:
                n_syntax[v] += 1
            if r["timed_out"]:
                n_timeout[v] += 1
            item_results[v] = {
                "passed": r["passed"],
                "syntax_error": r["syntax_error"],
                "timed_out": r["timed_out"],
            }
        per_item.append({
            "prompt_id": problem.get("prompt_id"),
            "has_fence": has_fence,
            "clean_start": clean_start,
            "results": item_results,
        })

    def _rate(count: int) -> float:
        return (count / n) if n else 0.0

    pass_at_1 = {v: _rate(n_passed[v]) for v in variants}
    syntax_error_rate = {v: _rate(n_syntax[v]) for v in variants}
    timeout_rate = {v: _rate(n_timeout[v]) for v in variants}

    out: Dict[str, Any] = {
        "n": n,
        "scoring_method": SCORING_METHOD_NAME,
        "extractions": list(variants),
        "pass_at_1": pass_at_1,
        "n_passed": n_passed,
        "syntax_error_rate": syntax_error_rate,
        "timeout_rate": timeout_rate,
        "fence_rate": _rate(n_fence),
        "clean_code_start_rate": _rate(n_clean_start),
        "per_item": per_item,
    }

    # Extraction delta + delta-of-delta are defined RELATIVE TO the raw baseline.
    if "raw" in variants:
        raw_p = pass_at_1["raw"]
        extraction_delta = {v: pass_at_1[v] - raw_p for v in variants}
        out["extraction_delta"] = extraction_delta
        deltas = list(extraction_delta.values())
        out["extraction_delta_of_delta"] = (max(deltas) - min(deltas)) if deltas else 0.0

    return out
