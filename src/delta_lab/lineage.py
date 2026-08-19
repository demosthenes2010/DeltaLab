"""Donor lineage helper — Phase 16 Lane B base-lineage discipline.

This module supports the lineage-stratified re-run of the B1
sign-agreement audit (`scripts/lane_b_audits/sign_agreement.py
--lineage-stratify`) and any other Lane B / Lane K audit that needs to
distinguish donors derived from a *raw* base model from donors derived
from an *instruct*-tuned ancestor.

Background — see
``runs/r15_research_front_prep/lane_b_zero_cloud_audits/B1_results/B1_STATS_REPORT.md``
§6.5: when the audit base is raw ``Llama-3.1-8B`` but two donors descend
from ``Llama-3.1-8B-Instruct``, both donors' measured deltas-from-raw
share the entire ``instruct_delta`` component. This mechanically inflates
the sign-agreement metric for that pair, regardless of any donor-specific
overlap. The lineage helper packages the per-donor lineage label and the
pair-level lineage-class string so audits can stratify by lineage.

Design notes
------------
- ``LINEAGE_MAP_SUPERLLAMA`` is the canonical source of truth for the
  6-donor SuperLlama pool. Its labels were established by the
  ``_name_or_path`` scan documented in B1_STATS_REPORT.md §6.5 + the
  Storm and FuseChat HF cards.
- ``read_donor_lineage_from_config`` is a *fallback* heuristic: it
  reads ``config.json`` and inspects the ``_name_or_path`` field. It
  returns ``"unknown"`` whenever the field is missing or does not
  contain ``"instruct"`` (case-insensitive). For the canonical pool,
  prefer ``LINEAGE_MAP_SUPERLLAMA`` lookup; the file-based heuristic
  is for new donors that have not yet been registered.
- The pair-class string is canonicalised: it is always ordered
  ``raw_x_*`` rather than ``*_x_raw``. ``pair_lineage_class("storm",
  "openmath2")`` and ``pair_lineage_class("openmath2", "storm")`` both
  return ``"raw_x_instruct"``. Callers should not rely on argument
  order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DonorLineage:
    """Per-donor lineage record.

    Attributes
    ----------
    donor_id:
        The lab-canonical donor id (subdir name under
        ``runs/lane_b_donor_mirror/``).
    lineage:
        One of ``{"raw", "instruct", "unknown"}``. ``"raw"`` means the
        donor is derived from the raw base (``Llama-3.1-8B``).
        ``"instruct"`` means it is derived from the
        ``Llama-3.1-8B-Instruct`` ancestor. ``"unknown"`` is the
        fallback when no source can be identified.
    claimed_parent_id:
        The Hugging Face id (or literal path) the donor's config
        ``_name_or_path`` claims as its upstream parent. ``None`` if
        the field is absent from the donor's config.
    """

    donor_id: str
    lineage: str
    claimed_parent_id: Optional[str] = None

    def __post_init__(self) -> None:
        valid_lineage = {"raw", "instruct", "unknown"}
        if self.lineage not in valid_lineage:
            raise ValueError(
                f"DonorLineage.lineage must be one of {sorted(valid_lineage)}, "
                f"got {self.lineage!r}"
            )


# ---------------------------------------------------------------------------
# Canonical map — SuperLlama 6-donor pool
# ---------------------------------------------------------------------------

# Per B1_STATS_REPORT.md §6.5 (with confirmation by `_name_or_path`
# scans of `runs/lane_b_donor_mirror/<donor>/config.json`):
#   - openmath2: HF docs (nvidia/OpenMath2-Llama3.1-8B); raw-base derived.
#   - tulu_31: _name_or_path = "allenai/Llama-3.1-Tulu-3-8B-DPO"; raw-base.
#   - deepseek_r1_distill: HF docs (deepseek-ai/DeepSeek-R1-Distill-Llama-8B);
#     raw-base derived.
#   - nemotron_nano: _name_or_path = "nvidia/Llama-3.1-Nemotron-Nano-8B-v1";
#     raw-base.
#   - storm: _name_or_path = "akjindal53244/Llama-3.1-Storm-8B"; HF card
#     attests Llama-3.1-8B-Instruct ancestry.
#   - fusechat: _name_or_path = literal path containing
#     "Llama-3.1-8B-Instruct-SFT-v1.5"; instruct ancestry.

LINEAGE_MAP_SUPERLLAMA: Dict[str, DonorLineage] = {
    "openmath2": DonorLineage(
        donor_id="openmath2",
        lineage="raw",
        claimed_parent_id=None,  # Field absent in config; HF docs source.
    ),
    "tulu_31": DonorLineage(
        donor_id="tulu_31",
        lineage="raw",
        claimed_parent_id="allenai/Llama-3.1-Tulu-3-8B-DPO",
    ),
    "deepseek_r1_distill": DonorLineage(
        donor_id="deepseek_r1_distill",
        lineage="raw",
        claimed_parent_id=None,  # Field absent in config; HF docs source.
    ),
    "nemotron_nano": DonorLineage(
        donor_id="nemotron_nano",
        lineage="raw",
        claimed_parent_id="nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
    ),
    "storm": DonorLineage(
        donor_id="storm",
        lineage="instruct",
        claimed_parent_id="akjindal53244/Llama-3.1-Storm-8B",
    ),
    "fusechat": DonorLineage(
        donor_id="fusechat",
        lineage="instruct",
        claimed_parent_id=(
            "/GLOBALFS/gznwp_3/qxj/lgzhong/LLaMA-Factory/saves/llama31/"
            "Llama-3.1-8B-Instruct-SFT-v1.5"
        ),
    ),
}


# ---------------------------------------------------------------------------
# Pair-class canonicalisation
# ---------------------------------------------------------------------------

# The three valid pair-class strings, in canonical (sorted) order.
# Callers should not introduce new strings; the audit's stratum CSV
# header is keyed off these literals.
RAW_X_RAW = "raw_x_raw"
RAW_X_INSTRUCT = "raw_x_instruct"
INSTRUCT_X_INSTRUCT = "instruct_x_instruct"


def pair_lineage_class(d_i: DonorLineage, d_j: DonorLineage) -> str:
    """Return the canonical lineage-class string for a donor pair.

    The string is one of:
      - ``"raw_x_raw"`` — both donors derived from the raw base.
      - ``"raw_x_instruct"`` — one donor raw, the other instruct.
      - ``"instruct_x_instruct"`` — both donors derived from
        ``Llama-3.1-8B-Instruct``.

    Argument order does not matter: the returned class is canonicalised
    so that ``pair_lineage_class(storm, openmath2)`` and
    ``pair_lineage_class(openmath2, storm)`` return the same string.

    Raises
    ------
    ValueError
        If either donor's ``lineage`` is ``"unknown"``. The audit must
        not silently sweep unknown-lineage donors into a stratum.
    """
    if d_i.lineage == "unknown" or d_j.lineage == "unknown":
        raise ValueError(
            "pair_lineage_class requires both donors' lineage to be "
            "resolved (raw or instruct); got "
            f"{d_i.donor_id}={d_i.lineage}, {d_j.donor_id}={d_j.lineage}"
        )

    pair = sorted([d_i.lineage, d_j.lineage])
    # After sort, the only canonical orderings are
    #   ["instruct", "instruct"], ["instruct", "raw"], ["raw", "raw"]
    if pair == ["raw", "raw"]:
        return RAW_X_RAW
    if pair == ["instruct", "instruct"]:
        return INSTRUCT_X_INSTRUCT
    # Mixed: must be one raw + one instruct.
    return RAW_X_INSTRUCT


# ---------------------------------------------------------------------------
# Config-file inspection
# ---------------------------------------------------------------------------


def read_donor_lineage_from_config(donor_dir: Path) -> str:
    """Inspect ``donor_dir/config.json`` and return a lineage label.

    The function reads the ``_name_or_path`` field of ``config.json``
    and case-insensitively matches the substring ``"instruct"``. If
    the field is absent, or ``config.json`` is missing or unreadable,
    or the field does not contain ``"instruct"``, the function returns
    ``"unknown"``. Otherwise it returns ``"instruct"``.

    Note: this fallback is conservative on purpose. It only fires
    ``"instruct"`` when the source string is unambiguous (the HF id or
    literal path contains the word). For raw-base donors that do not
    have ``_name_or_path`` set (openmath2 and deepseek_r1_distill in
    the SuperLlama pool), this function returns ``"unknown"``. Callers
    should consult the canonical ``LINEAGE_MAP_SUPERLLAMA`` first and
    fall back to this heuristic only for un-registered donors.

    The string ``"unknown"`` is intentionally distinct from ``"raw"``:
    a missing/absent ``_name_or_path`` is not evidence of raw-base
    ancestry, only of an unspecified source.

    Parameters
    ----------
    donor_dir:
        Directory containing the donor's checkpoint files (must
        contain ``config.json`` at the top level).

    Returns
    -------
    str
        One of ``{"raw", "instruct", "unknown"}``. Currently this
        function never returns ``"raw"`` — it only confirms
        ``"instruct"`` from the source string and returns ``"unknown"``
        otherwise. The ``"raw"`` value is reserved for the
        ``LINEAGE_MAP_SUPERLLAMA`` canonical lookup.
    """
    config_path = donor_dir / "config.json"
    if not config_path.is_file():
        return "unknown"
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unknown"
    name_or_path = cfg.get("_name_or_path")
    if not isinstance(name_or_path, str):
        return "unknown"
    if "instruct" in name_or_path.lower():
        return "instruct"
    return "unknown"


# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------


def get_lineage(
    donor_id: str,
    lineage_map: Optional[Dict[str, DonorLineage]] = None,
) -> DonorLineage:
    """Return the ``DonorLineage`` record for ``donor_id``.

    Looks up ``donor_id`` in ``lineage_map`` (defaults to
    ``LINEAGE_MAP_SUPERLLAMA``).

    Raises
    ------
    KeyError
        If the donor is not present in the map.
    """
    if lineage_map is None:
        lineage_map = LINEAGE_MAP_SUPERLLAMA
    if donor_id not in lineage_map:
        raise KeyError(
            f"donor_id {donor_id!r} not in lineage map "
            f"(known: {sorted(lineage_map)})"
        )
    return lineage_map[donor_id]


__all__ = [
    "DonorLineage",
    "LINEAGE_MAP_SUPERLLAMA",
    "RAW_X_RAW",
    "RAW_X_INSTRUCT",
    "INSTRUCT_X_INSTRUCT",
    "pair_lineage_class",
    "read_donor_lineage_from_config",
    "get_lineage",
]
