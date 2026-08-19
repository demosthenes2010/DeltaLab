"""Unified eval-only configuration schema for Delta Lab experiments.

This module provides a structured config schema for **evaluation-only** runs
where candidate models already exist on disk (as raw donors, blends, or
merged checkpoints) and the task is to score them against one or more
eval rails.  It is NOT a replacement for the full pipeline configs
(``configs/CONFIG_TEMPLATE.yaml`` / ``configs/EXPERIMENT_TEMPLATE.yaml``)
which cover base+donor+merge+verification+eval end-to-end.

The schema is loadable from YAML so that experiments are config-driven,
not code-driven.  Every experiment script should load an ``EvalRunConfig``
rather than hardcoding model lists, scorer names, or output paths.

Usage::

    from delta_lab.eval_config import EvalRunConfig

    cfg = EvalRunConfig.from_yaml("configs/my_experiment.yaml")
    # cfg.candidates, cfg.rails, cfg.output_dir, etc.

YAML format::

    output_dir: runs/my_experiment
    device: "cuda:0"
    max_prompts: 0
    scorers:
      - numeric_final_answer
      - wrapper_tolerant_numeric_v3
    save_raw_jsonl: true
    same_run_base: true
    process_per_rail: true

    candidates:
      base:
        type: base
        repo: unsloth/Meta-Llama-3.1-8B-Instruct
      om2_raw:
        type: raw
        donor: openmath2
        repo: nvidia/OpenMath2-Llama3.1-8B
      om2_blend_025:
        type: blend
        donor: openmath2
        lambda_val: 0.25
        repo: ""

    rails:
      - rail_id: retention_hard
        data_path: configs/transfer_hard/eval_retention_hard.yaml
        scorer: mcq_letter
        n_prompts: 200
        answer_type: mcq
      - rail_id: transfer_hard_numeric
        data_path: configs/transfer_hard/acq_transfer_hard_numeric.yaml
        scorer: numeric_final_answer
        n_prompts: 200
        answer_type: numeric
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .config_parsing import parse_bool, parse_nonnegative_int


# ---------------------------------------------------------------------------
# Default scorer list -- both names verified against SCORING_FUNCTIONS
# registry in delta_lab.eval_runner.
# ---------------------------------------------------------------------------
DEFAULT_SCORERS = [
    "numeric_final_answer",
    "wrapper_tolerant_numeric_v3",
]

# Valid candidate types.
VALID_CANDIDATE_TYPES = {"base", "raw", "blend", "merge", "distilled", "control"}

# Valid answer types for rails.
VALID_ANSWER_TYPES = {"numeric", "mcq", "structural", "freeform"}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CandidateSpec:
    """Specification for a single candidate model to evaluate.

    Parameters
    ----------
    candidate_id:
        Unique identifier for this candidate within the run.
    type:
        One of ``"base"``, ``"raw"``, ``"blend"``, ``"merge"``,
        ``"distilled"``, ``"control"``.
    donor:
        Donor model identifier (empty for base/control candidates).
    lambda_val:
        Blend lambda value (0.0 for non-blend candidates).
    repo:
        HuggingFace repo ID or local path to model weights.
    """
    candidate_id: str
    type: str
    donor: str = ""
    lambda_val: float = 0.0
    repo: str = ""

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("CandidateSpec.candidate_id must be non-empty.")
        if self.type not in VALID_CANDIDATE_TYPES:
            raise ValueError(
                f"CandidateSpec.type must be one of {sorted(VALID_CANDIDATE_TYPES)}, "
                f"got {self.type!r}"
            )


@dataclass
class RailSpec:
    """Specification for a single evaluation rail.

    Parameters
    ----------
    rail_id:
        Unique identifier for this rail within the run.
    data_path:
        Path to the YAML file containing prompts for this rail.
    scorer:
        Default scoring method name (must be registered in
        ``SCORING_FUNCTIONS``).
    n_prompts:
        Number of prompts to use (0 = all prompts in the suite).
    answer_type:
        One of ``"numeric"``, ``"mcq"``, ``"structural"``, ``"freeform"``.
    """
    rail_id: str
    data_path: str
    scorer: str = "exact_match"
    n_prompts: int = 0
    answer_type: str = "numeric"

    def __post_init__(self) -> None:
        if not self.rail_id:
            raise ValueError("RailSpec.rail_id must be non-empty.")
        if not self.data_path:
            raise ValueError(
                f"RailSpec '{self.rail_id}': data_path must be non-empty."
            )
        if self.answer_type not in VALID_ANSWER_TYPES:
            raise ValueError(
                f"RailSpec '{self.rail_id}': answer_type must be one of "
                f"{sorted(VALID_ANSWER_TYPES)}, got {self.answer_type!r}"
            )


@dataclass
class EvalRunConfig:
    """Unified configuration for any evaluation run.

    All fields have sensible defaults so that minimal YAML files work.
    The only truly required fields are ``candidates`` (at least one)
    and ``rails`` (at least one).

    Parameters
    ----------
    candidates:
        Mapping from candidate_id to CandidateSpec.
    rails:
        List of RailSpec objects.
    output_dir:
        Directory for all output artifacts.
    device:
        PyTorch device string (e.g., ``"cuda:0"``).
    max_prompts:
        Global prompt cap across all rails (0 = no cap).
    scorers:
        List of scorer names to apply (for dual-scoring runs).
        Scripts decide which rails get dual-scored, typically by
        checking ``rail.answer_type == "numeric"``.
    save_raw_jsonl:
        Whether to save raw per-prompt JSONL output.
    same_run_base:
        Whether to re-evaluate the base model in the same run
        (eliminates cross-run variance).
    process_per_rail:
        Whether to process rails one at a time (reduces peak VRAM
        for multi-rail runs).
    """
    candidates: Dict[str, CandidateSpec] = field(default_factory=dict)
    rails: List[RailSpec] = field(default_factory=list)
    output_dir: str = "runs/eval_output"
    device: str = "cuda:0"
    max_prompts: int = 0
    scorers: List[str] = field(default_factory=lambda: list(DEFAULT_SCORERS))
    save_raw_jsonl: bool = True
    same_run_base: bool = True
    process_per_rail: bool = True

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Run all validation checks."""
        if not self.candidates:
            raise ValueError("EvalRunConfig must have at least one candidate.")
        if not self.rails:
            raise ValueError("EvalRunConfig must have at least one rail.")

        # Check for duplicate candidate IDs (keys are unique by dict contract,
        # but validate the inner candidate_id matches the key).
        for key, spec in self.candidates.items():
            if spec.candidate_id != key:
                raise ValueError(
                    f"Candidate key '{key}' does not match "
                    f"CandidateSpec.candidate_id '{spec.candidate_id}'."
                )

        # Check for duplicate rail IDs.
        rail_ids = [r.rail_id for r in self.rails]
        seen: set = set()
        for rid in rail_ids:
            if rid in seen:
                raise ValueError(f"Duplicate rail_id: '{rid}'.")
            seen.add(rid)

        # Validate max_prompts is non-negative.
        self.max_prompts = parse_nonnegative_int(
            self.max_prompts, field_name="max_prompts",
        )

    def validate_scorers(self) -> List[str]:
        """Check that all named scorers exist in SCORING_FUNCTIONS.

        Checks both the top-level ``scorers`` list AND each rail's
        ``scorer`` field.  Returns a list of scorer names that are
        NOT registered.  Import is deferred to avoid circular imports
        at module load.
        """
        from .eval_runner import SCORING_FUNCTIONS

        missing = [n for n in self.scorers if n not in SCORING_FUNCTIONS]
        missing += [
            r.scorer for r in self.rails if r.scorer not in SCORING_FUNCTIONS
        ]
        return missing

    # ------------------------------------------------------------------
    # YAML I/O
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str) -> "EvalRunConfig":
        """Load an EvalRunConfig from a YAML file.

        The YAML ``candidates`` block is a dict-of-dicts where each key
        becomes the ``candidate_id``.  The ``rails`` block is a list of
        dicts.
        """
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if raw is None:
            raise ValueError(f"Empty or unparseable YAML file: {path}")
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, data: dict) -> "EvalRunConfig":
        """Construct an EvalRunConfig from a plain dict (e.g., parsed YAML)."""
        data = copy.deepcopy(data)

        # Parse candidates.
        raw_candidates = data.pop("candidates", {})
        if not isinstance(raw_candidates, dict):
            raise TypeError(
                f"'candidates' must be a dict, got {type(raw_candidates).__name__}"
            )
        candidates: Dict[str, CandidateSpec] = {}
        for cid, cdata in raw_candidates.items():
            if not isinstance(cdata, dict):
                raise TypeError(
                    f"Candidate '{cid}' must be a dict, "
                    f"got {type(cdata).__name__}"
                )
            cdata.setdefault("candidate_id", cid)
            candidates[cid] = CandidateSpec(**cdata)

        # Parse rails.
        raw_rails = data.pop("rails", [])
        if not isinstance(raw_rails, list):
            raise TypeError(
                f"'rails' must be a list, got {type(raw_rails).__name__}"
            )
        rails: List[RailSpec] = []
        for rdata in raw_rails:
            if not isinstance(rdata, dict):
                raise TypeError(
                    f"Each rail must be a dict, got {type(rdata).__name__}"
                )
            rails.append(RailSpec(**rdata))

        # Parse scorers (may be a list of strings).
        scorers = data.pop("scorers", list(DEFAULT_SCORERS))
        if not isinstance(scorers, list):
            raise TypeError(
                f"'scorers' must be a list, got {type(scorers).__name__}"
            )

        # Parse booleans strictly.
        save_raw_jsonl = parse_bool(
            data.pop("save_raw_jsonl", True), field_name="save_raw_jsonl",
        )
        same_run_base = parse_bool(
            data.pop("same_run_base", True), field_name="same_run_base",
        )
        process_per_rail = parse_bool(
            data.pop("process_per_rail", True), field_name="process_per_rail",
        )

        # Remaining scalar fields.
        output_dir = str(data.pop("output_dir", "runs/eval_output"))
        device = str(data.pop("device", "cuda:0"))
        max_prompts = data.pop("max_prompts", 0)

        # Warn on unknown keys.
        unknown = set(data.keys())
        if unknown:
            import warnings
            warnings.warn(
                f"EvalRunConfig: unknown keys ignored: {sorted(unknown)}",
                stacklevel=2,
            )

        return cls(
            candidates=candidates,
            rails=rails,
            output_dir=output_dir,
            device=device,
            max_prompts=max_prompts,
            scorers=scorers,
            save_raw_jsonl=save_raw_jsonl,
            same_run_base=same_run_base,
            process_per_rail=process_per_rail,
        )

    def to_dict(self) -> dict:
        """Serialize to a plain dict suitable for YAML output."""
        return {
            "output_dir": self.output_dir,
            "device": self.device,
            "max_prompts": self.max_prompts,
            "scorers": list(self.scorers),
            "save_raw_jsonl": self.save_raw_jsonl,
            "same_run_base": self.same_run_base,
            "process_per_rail": self.process_per_rail,
            "candidates": {
                cid: {
                    "candidate_id": spec.candidate_id,
                    "type": spec.type,
                    "donor": spec.donor,
                    "lambda_val": spec.lambda_val,
                    "repo": spec.repo,
                }
                for cid, spec in self.candidates.items()
            },
            "rails": [
                {
                    "rail_id": r.rail_id,
                    "data_path": r.data_path,
                    "scorer": r.scorer,
                    "n_prompts": r.n_prompts,
                    "answer_type": r.answer_type,
                }
                for r in self.rails
            ],
        }

    def to_yaml(self, path: str) -> None:
        """Write this config to a YAML file."""
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
