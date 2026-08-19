"""DIP Route Card schema -- validation and dataclass definition.

Mirrors the structure of PD-L3-8B-DS-L25_ROUTE_CARD.json (P25 Lane 1).
A route card is the single auditable record for a merge/distillation
candidate: who it is, what was measured, and what gates it passed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Gate vocabulary
# ---------------------------------------------------------------------------

VALID_GATES = frozenset({
    "DSCONF-A",
    "RET-CI-A",
    "RET-CI-B",
    "IFEVAL-A",
    "XRAIL-A",
    "XRAIL-B",
    "REBUILD-A",
    "ROUTE-A",
    "ROUTE-B",
})

# Sub-rail per-rail gate values (PASS/FAIL) are a different enum from
# top-level DIP gate verdicts.  We validate them separately.
VALID_SUBRAIL_VERDICTS = frozenset({"PASS", "FAIL"})


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------

@dataclass
class Identity:
    """Route card identity block."""
    route_id: str
    candidate_id: str
    route_type: str = ""
    status: str = ""
    supersedes: str = ""


@dataclass
class ModelRef:
    """HuggingFace model reference."""
    hf_id: str = ""
    canonical_id: str = ""
    revision: str = "main"


@dataclass
class MergeRecipe:
    """Merge recipe specification."""
    method: str = ""
    formula: str = ""
    # Use Any to allow float or other numeric types
    lambda_val: Any = None
    output_dtype: str = ""


@dataclass
class RouteCard:
    """Top-level route card matching PD-L3-8B-DS-L25_ROUTE_CARD.json."""
    identity: Identity = field(default_factory=Identity)
    base_model: ModelRef = field(default_factory=ModelRef)
    donor_model: ModelRef = field(default_factory=ModelRef)
    merge_recipe: MergeRecipe = field(default_factory=MergeRecipe)
    gate_verdict: str = ""
    gates: Dict[str, Any] = field(default_factory=dict)

    # Provenance
    provenance_bundle: str = ""

    # Raw data storage for the full card
    raw: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Required top-level sections in the JSON
# ---------------------------------------------------------------------------

_REQUIRED_TOP_LEVEL = (
    "identity",
    "base_model",
    "donor_model",
    "merge_recipe",
    "gate_verdict",
)

_REQUIRED_IDENTITY = ("route_id", "candidate_id")
_REQUIRED_BASE_MODEL = ("hf_id",)
_REQUIRED_DONOR_MODEL = ("hf_id",)
_REQUIRED_MERGE_RECIPE = ("method",)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_route_card(data: dict) -> Tuple[bool, List[str]]:
    """Validate a route card dict.

    Checks:
    - Required top-level sections are present.
    - identity has route_id and candidate_id.
    - base_model and donor_model have hf_id.
    - merge_recipe has method.
    - gate_verdict is a valid DIP gate label.
    - provenance_bundle is present and non-empty.
    - cold_rebuild.manifest_path is present when cold_rebuild section exists.

    Returns
    -------
    (valid, errors) where *valid* is True when errors is empty.
    """
    errors: List[str] = []

    # 1. Top-level section presence
    for section in _REQUIRED_TOP_LEVEL:
        if section not in data:
            errors.append(f"missing required top-level field: {section}")

    if errors:
        return (False, errors)

    # 2. Identity block
    identity = data.get("identity", {})
    if not isinstance(identity, dict):
        errors.append("identity must be a dict")
    else:
        for f in _REQUIRED_IDENTITY:
            if f not in identity or not identity[f]:
                errors.append(f"identity.{f} is required and must be non-empty")

    # 3. base_model
    base = data.get("base_model", {})
    if not isinstance(base, dict):
        errors.append("base_model must be a dict")
    else:
        for f in _REQUIRED_BASE_MODEL:
            if f not in base or not base[f]:
                errors.append(f"base_model.{f} is required and must be non-empty")

    # 4. donor_model
    donor = data.get("donor_model", {})
    if not isinstance(donor, dict):
        errors.append("donor_model must be a dict")
    else:
        for f in _REQUIRED_DONOR_MODEL:
            if f not in donor or not donor[f]:
                errors.append(
                    f"donor_model.{f} is required and must be non-empty"
                )

    # 5. merge_recipe
    recipe = data.get("merge_recipe", {})
    if not isinstance(recipe, dict):
        errors.append("merge_recipe must be a dict")
    else:
        for f in _REQUIRED_MERGE_RECIPE:
            if f not in recipe or not recipe[f]:
                errors.append(
                    f"merge_recipe.{f} is required and must be non-empty"
                )

    # 6. gate_verdict is a valid DIP gate label
    gv = data.get("gate_verdict", "")
    if gv not in VALID_GATES:
        errors.append(
            f"gate_verdict '{gv}' is not a valid DIP gate; "
            f"expected one of {sorted(VALID_GATES)}"
        )

    # 7. Provenance: provenance_bundle must be present and non-empty
    pb = data.get("provenance_bundle")
    if not pb:
        errors.append("provenance_bundle is required and must be non-empty")

    # 8. cold_rebuild.manifest_path must be present when cold_rebuild exists
    cold = data.get("cold_rebuild")
    if cold is not None and isinstance(cold, dict):
        if "manifest_path" not in cold or not cold["manifest_path"]:
            errors.append(
                "cold_rebuild.manifest_path is required when "
                "cold_rebuild section is present"
            )

    return (len(errors) == 0, errors)
