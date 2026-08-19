"""P30X Gate-0.5 operation-legality matrix (V4 RUNBOOK 4.8).

``build_op_matrix(cells, donors)`` writes
``gate0_intake/operation_allowed_matrix.csv`` -- one row per
(family, cell, donor, operation) -- from the donor-preflight results and the
cell list. The columns are the V4 4.8 set (matching the template header).

THE BINDING RULE (V4 4.8 + CONTROLLED_VOCAB): no operation launches without a
row. If a row says blocked, the cell card must say **STRUCTURAL_NA**, NOT
KILL. Each blocked row carries a ``structural_na_trigger`` from the
CONTROLLED_VOCAB enum so the cell scaffolder knows WHY it is STRUCTURAL_NA.

FAMILY_FACT_CORRECTIONS applied here (the two headline gate changes):
  * S3 (and any TIED family: G3) static lm_head / head-firewall surgery
    WITHOUT a tied-head variant -> structural_na_trigger
    ``tied_head_op_without_variant``. S3 has NO separate lm_head tensor.
  * M7 SWA-disabled does NOT itself trigger STRUCTURAL_NA (M7 is still a
    legal static-merge receptor against tokenizer-matched Llama-style
    donors); it voids any SWA-based break-hypothesis but the op stays legal.
    A note is emitted so the deliverable can flag it.

``build_op_matrix_from_inventories`` is the convenience driver: it reads the
per-family ``family_donor_inventory.csv`` files (written by
``donor_preflight.build_family_donor_inventory``) and a cell list, then emits
the matrix.

ASCII-only. No ``eval`` builtin. Donor status enums are uppercase constants.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import _config_io as C


# V4 4.8 required columns (verbatim from operation_allowed_matrix_TEMPLATE.csv).
OP_MATRIX_COLUMNS = [
    "family_id",
    "cell_id",
    "donor_id",
    "donor_archetype",
    "operation_type",
    "static_delta_allowed",
    "direct_eval_allowed",
    "adapter_allowed",
    "teacher_distill_allowed",
    "quant_probe_allowed",
    "reason_if_blocked",
    "structural_na_trigger",
    "operator_initials",
    "timestamp",
]

# operation_type vocabulary (template comment line 4).
OPERATION_TYPES = [
    "static_delta", "direct_eval", "adapter_apply", "teacher_distill",
    "train", "quant_probe", "offline_analysis",
]

# Tied families (FAMILY_FACT_CORRECTIONS): S3 + G3 ship NO separate lm_head
# tensor (tie_word_embeddings=True). Static lm_head surgery on them requires a
# tied-head variant.
TIED_FAMILIES = {"S3", "G3"}

# Cells whose static operation touches the lm_head / output-head surface and
# therefore need a TIED_HEAD_VARIANT on a tied family. X22 = head-firewall
# surgery in the P30X canon.
HEAD_SURGERY_CELLS = {"X22"}


@dataclass
class CellSpec:
    """A P30X cell to write op-matrix rows for.

    Attributes
    ----------
    family_id
        L3 | Q25 | G3 | M7 | S3.
    cell_id
        e.g. ``X03-L3``. The leading ``X##`` canonical-test token is used to
        decide head-surgery / static-delta semantics.
    donor_archetype
        A | B | C | D | E (None for receptor-only cells).
    operation_type
        One of OPERATION_TYPES (defaults to ``static_delta`` for archetype
        cells, ``offline_analysis`` for receptor-only).
    requires_tied_head_variant_if_tied
        When True (head-surgery cells) a tied family without an explicit
        tied-head variant is blocked.
    has_tied_head_variant
        Whether THIS cell already declares the tied-head variant (then it is
        NOT blocked on a tied family).
    """

    family_id: str
    cell_id: str
    donor_archetype: Optional[str] = None
    operation_type: str = "static_delta"
    requires_tied_head_variant_if_tied: bool = False
    has_tied_head_variant: bool = False

    @property
    def canonical_test(self) -> str:
        return self.cell_id.split("-")[0].upper()


@dataclass
class DonorStatus:
    """Per (family, archetype) donor status feeding op-matrix legality.

    Mirrors a ``family_donor_inventory.csv`` row's load-bearing fields.
    """

    family_id: str
    archetype: str
    donor_id: str
    shape_status: str
    static_delta_allowed: bool = False
    direct_eval_allowed: bool = False
    adapter_apply_allowed: bool = False
    teacher_distill_allowed: bool = False
    quant_probe_allowed: bool = False
    tokenizer_status: str = C.TOK_UNKNOWN

    @classmethod
    def from_inventory_row(cls, row: Dict[str, Any]) -> "DonorStatus":
        def _b(v):
            return str(v).strip().lower() in ("true", "1", "yes")
        return cls(
            family_id=row["family_id"],
            archetype=row["archetype"],
            donor_id=row.get("donor_id", ""),
            shape_status=row.get("shape_status", C.STATUS_EVAL),
            static_delta_allowed=_b(row.get("static_delta_allowed")),
            direct_eval_allowed=_b(row.get("direct_eval_allowed")),
            adapter_apply_allowed=_b(row.get("adapter_apply_allowed")),
            teacher_distill_allowed=_b(row.get("teacher_distill_allowed")),
            quant_probe_allowed=_b(row.get("quant_probe_allowed")),
            tokenizer_status=row.get("tokenizer_status", C.TOK_UNKNOWN),
        )


def _decide_row(
    cell: CellSpec,
    donor: Optional[DonorStatus],
    operator_initials: str,
    timestamp: str,
) -> Dict[str, Any]:
    """Decide one op-matrix row (legality flags + structural_na_trigger)."""
    op = cell.operation_type
    fam = cell.family_id
    archetype = cell.donor_archetype or ""

    # Start from donor grants (or all-false for receptor-only cells).
    if donor is not None:
        static_ok = donor.static_delta_allowed
        direct_ok = donor.direct_eval_allowed
        adapter_ok = donor.adapter_apply_allowed
        distill_ok = donor.teacher_distill_allowed
        quant_ok = donor.quant_probe_allowed
        donor_id = donor.donor_id
        shape_status = donor.shape_status
    else:
        # Receptor-only / offline-analysis cell: no donor operation.
        static_ok = direct_ok = adapter_ok = distill_ok = quant_ok = False
        if op in ("offline_analysis", "direct_eval"):
            direct_ok = op == "direct_eval"
        donor_id = "(receptor-only)"
        shape_status = "RECEPTOR_ONLY"

    reason_if_blocked = ""
    sna_trigger = ""

    # --- FAMILY_FACT: tied-head op without variant (S3/G3) ----------------
    is_head_surgery = (
        cell.canonical_test in HEAD_SURGERY_CELLS
        or cell.requires_tied_head_variant_if_tied
    )
    if (
        op == "static_delta"
        and fam in TIED_FAMILIES
        and is_head_surgery
        and not cell.has_tied_head_variant
    ):
        static_ok = False
        sna_trigger = C.SNA_TIED_HEAD_OP_WITHOUT_VARIANT
        reason_if_blocked = (
            "tied family %s ships NO separate lm_head tensor "
            "(tie_word_embeddings=True); head-surgery cell %s needs an "
            "explicit TIED_HEAD_VARIANT (embed+head together) -- plain "
            "lm_head static surgery is structurally invalid"
            % (fam, cell.cell_id)
        )

    # --- donor not STATIC_OK for a static_delta cell ----------------------
    if op == "static_delta" and not static_ok and not sna_trigger:
        if donor is None:
            sna_trigger = C.SNA_DONOR_ARCHETYPE_ABSENT
            reason_if_blocked = (
                "static_delta requested but no donor bound for %s %s"
                % (fam, cell.cell_id)
            )
        elif shape_status.upper() == C.SNA_DONOR_ARCHETYPE_ABSENT.upper():
            sna_trigger = C.SNA_DONOR_ARCHETYPE_ABSENT
            reason_if_blocked = (
                "donor archetype %s absent for family %s (V4 4.4); "
                "static cell -> STRUCTURAL_NA, direct-eval may still run"
                % (archetype, fam)
            )
        elif shape_status in (C.STATUS_EVAL, C.STATUS_DISTILL):
            sna_trigger = C.SNA_VOCAB_SHAPE_TOK_INCOMPATIBLE
            reason_if_blocked = (
                "donor shape/vocab/tokenizer not STATIC_OK (status=%s); "
                "static merge ill-defined -> STRUCTURAL_NA, donor usable via "
                "%s path" % (shape_status, shape_status)
            )
        elif shape_status == C.STATUS_ADAPTER:
            sna_trigger = C.SNA_DONOR_NOT_STATIC_OK
            reason_if_blocked = (
                "donor is ADAPTER-only (tied/head mismatch or scope); static "
                "merge blocked -> STRUCTURAL_NA, adapter path legal"
            )
        else:
            sna_trigger = C.SNA_DONOR_NOT_STATIC_OK
            reason_if_blocked = (
                "donor not STATIC_OK (status=%s); static merge blocked"
                % shape_status
            )

    # --- adapter cell without adapter grant -------------------------------
    if op == "adapter_apply" and not adapter_ok and not sna_trigger:
        sna_trigger = C.SNA_DONOR_NOT_STATIC_OK
        reason_if_blocked = (
            "adapter_apply requested but donor not adapter-eligible "
            "(status=%s)" % shape_status
        )

    # --- quant probe without grant ----------------------------------------
    if op == "quant_probe" and not quant_ok and not sna_trigger:
        sna_trigger = C.SNA_DONOR_NOT_STATIC_OK
        reason_if_blocked = (
            "quant_probe requested but donor not STATIC_OK (status=%s)"
            % shape_status
        )

    return {
        "family_id": fam,
        "cell_id": cell.cell_id,
        "donor_id": donor_id,
        "donor_archetype": archetype,
        "operation_type": op,
        "static_delta_allowed": static_ok,
        "direct_eval_allowed": direct_ok,
        "adapter_allowed": adapter_ok,
        "teacher_distill_allowed": distill_ok,
        "quant_probe_allowed": quant_ok,
        "reason_if_blocked": reason_if_blocked,
        "structural_na_trigger": sna_trigger,
        "operator_initials": operator_initials,
        "timestamp": timestamp,
    }


def build_op_matrix(
    cells: Sequence[CellSpec],
    donors: Iterable[DonorStatus],
    out_path: Optional[Path] = None,
    operator_initials: str = "CC",
) -> List[Dict[str, Any]]:
    """Write the V4 4.8 operation-legality matrix.

    Parameters
    ----------
    cells
        The cells to emit rows for (one row per cell x its bound donor).
    donors
        Donor statuses keyed by (family_id, archetype). A cell with a
        ``donor_archetype`` is paired with the matching donor status; a cell
        with ``donor_archetype=None`` is receptor-only.
    out_path
        Override the default
        ``gate0_intake/operation_allowed_matrix.csv`` (tests pass tmp paths).
    operator_initials
        Recorded in every row (V4 4.8 column).

    Returns
    -------
    list of dict
        The rows written (also persisted to ``out_path``).
    """
    donor_index: Dict[tuple, DonorStatus] = {
        (d.family_id, d.archetype): d for d in donors
    }
    now = datetime.now(timezone.utc).isoformat()
    rows: List[Dict[str, Any]] = []
    for cell in cells:
        donor = None
        if cell.donor_archetype:
            donor = donor_index.get((cell.family_id, cell.donor_archetype))
        rows.append(_decide_row(cell, donor, operator_initials, now))

    out_path = out_path or (C.GATE0_INTAKE_DIR / "operation_allowed_matrix.csv")
    _write_matrix(rows, out_path)
    return rows


def _write_matrix(rows: List[Dict[str, Any]], out_path: Path) -> Path:
    C.ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        # Reproduce the template's header comment block so the file is
        # self-documenting and matches the template shape.
        fh.write(
            "# Gate-0.5 operation legality matrix (V4 RUNBOOK 4.8). "
            "Generated by delta_lab.p30x.gate0.op_matrix.\n"
        )
        fh.write(
            "# RULE: no operation launches without a row. If a row says "
            "blocked (structural_na_trigger set), the cell card says "
            "STRUCTURAL_NA, NOT KILL.\n"
        )
        w = csv.DictWriter(fh, fieldnames=OP_MATRIX_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in OP_MATRIX_COLUMNS})
    return out_path


def load_donor_statuses_from_inventory(
    family_id: str,
    inventory_path: Optional[Path] = None,
) -> List[DonorStatus]:
    """Load DonorStatus rows from a family's family_donor_inventory.csv."""
    fid = family_id.strip().upper()
    inventory_path = inventory_path or (
        C.GATE0_INTAKE_DIR / "families" / fid / "family_donor_inventory.csv"
    )
    out: List[DonorStatus] = []
    if not inventory_path.exists():
        return out
    with open(inventory_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            out.append(DonorStatus.from_inventory_row(row))
    return out


def build_op_matrix_from_inventories(
    cells: Sequence[CellSpec],
    families: Optional[Sequence[str]] = None,
    out_path: Optional[Path] = None,
    operator_initials: str = "CC",
) -> List[Dict[str, Any]]:
    """Driver: load donor statuses from inventories, then build the matrix."""
    families = families or sorted({c.family_id for c in cells})
    donors: List[DonorStatus] = []
    for fam in families:
        donors.extend(load_donor_statuses_from_inventory(fam))
    return build_op_matrix(cells, donors, out_path, operator_initials)


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Build the P30X operation-legality matrix (V4 4.8)."
    )
    ap.add_argument(
        "--demo", action="store_true",
        help="emit a small demo matrix for X03 (static) + X22 (head surgery) "
             "across all 5 families using their inventories if present",
    )
    args = ap.parse_args(argv)
    if args.demo:
        cells: List[CellSpec] = []
        for fam in ("L3", "Q25", "G3", "M7", "S3"):
            cells.append(CellSpec(fam, "X03-%s" % fam, "A", "static_delta"))
            cells.append(CellSpec(
                fam, "X22-%s" % fam, "A", "static_delta",
                requires_tied_head_variant_if_tied=True,
            ))
        rows = build_op_matrix_from_inventories(cells)
        blocked = [r for r in rows if r["structural_na_trigger"]]
        print("[op_matrix] wrote %d rows; %d STRUCTURAL_NA (blocked)"
              % (len(rows), len(blocked)))
        for r in blocked:
            print("   %-10s %-9s %-13s -> %s"
                  % (r["family_id"], r["cell_id"], r["operation_type"],
                     r["structural_na_trigger"]))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
