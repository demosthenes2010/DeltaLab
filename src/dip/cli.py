"""DIP SDK CLI -- Command-line interface for the Deterministic Interface Protocol.

Entry point for scoring, auditing, certifying, and managing route cards.

Usage:
    python -m dip score --rail RAIL --model MODEL --prompts PROMPTS --out receipts.jsonl
    python -m dip audit --route-card CARD --rails rails.yaml --out audit_report.md
    python -m dip certify --route-card CARD --evidence EVIDENCE_DIR --out certification.json
    python -m dip route-card validate --card CARD
    python -m dip route-card build --evidence EVIDENCE_DIR --out CARD.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from . import __version__
from .auditor import audit_route_card, certify_route_card
from .route_card import validate_route_card


def _cmd_score(args: argparse.Namespace) -> int:
    """Score a model on a rail (stub in v0.1)."""
    print(f"score: not yet implemented (v0.1-internal)")
    print(f"  rail:    {args.rail}")
    print(f"  model:   {args.model}")
    print(f"  prompts: {args.prompts}")
    print(f"  out:     {args.out}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    """Audit a route card against rails."""
    card_path = args.route_card
    rails_yaml = args.rails
    out_path = args.out

    if not os.path.isfile(card_path):
        print(f"ERROR: route card not found: {card_path}", file=sys.stderr)
        return 1

    result = audit_route_card(card_path, rails_yaml=rails_yaml)

    # Build markdown report
    lines: List[str] = []
    lines.append("# DIP Audit Report")
    lines.append("")
    lines.append(f"**Route Card:** `{card_path}`")
    lines.append(f"**Rails:** `{rails_yaml}`")
    lines.append(f"**Verdict:** {'PASS' if result.passed else 'FAIL'}")
    lines.append("")

    if not result.route_card_valid:
        lines.append("## Route Card Validation Errors")
        lines.append("")
        for err in result.route_card_errors:
            lines.append(f"- {err}")
        lines.append("")

    if result.missing_evidence:
        lines.append("## Missing Evidence")
        lines.append("")
        for ep in result.missing_evidence:
            lines.append(f"- {ep}")
        lines.append("")

    if result.invalid_gates:
        lines.append("## Invalid Gates")
        lines.append("")
        for g in result.invalid_gates:
            lines.append(f"- {g}")
        lines.append("")

    if result.passed:
        lines.append("All checks passed.")
        lines.append("")

    report = "\n".join(lines)

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Audit report written to: {out_path}")
    else:
        print(report)

    return 0 if result.passed else 1


def _cmd_certify(args: argparse.Namespace) -> int:
    """Run certification on evidence directory."""
    card_path = args.route_card
    evidence_dir = args.evidence
    out_path = args.out

    if not os.path.isfile(card_path):
        print(f"ERROR: route card not found: {card_path}", file=sys.stderr)
        return 1

    if not os.path.isdir(evidence_dir):
        print(f"ERROR: evidence directory not found: {evidence_dir}",
              file=sys.stderr)
        return 1

    cert = certify_route_card(card_path, evidence_dir)

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cert, f, indent=2)
        print(f"Certification written to: {out_path}")
    else:
        print(json.dumps(cert, indent=2))

    status = "CERTIFIED" if cert["certified"] else "NOT CERTIFIED"
    print(f"Result: {status}")
    return 0 if cert["certified"] else 1


def _cmd_route_card_validate(args: argparse.Namespace) -> int:
    """Validate a route card JSON."""
    card_path = args.card

    if not os.path.isfile(card_path):
        print(f"ERROR: card not found: {card_path}", file=sys.stderr)
        return 1

    try:
        with open(card_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot parse card: {exc}", file=sys.stderr)
        return 1

    valid, errors = validate_route_card(data)

    if valid:
        print(f"VALID: {card_path}")
        return 0
    else:
        print(f"INVALID: {card_path}")
        for err in errors:
            print(f"  - {err}")
        return 1


def _cmd_route_card_build(args: argparse.Namespace) -> int:
    """Build route card from evidence (stub in v0.1)."""
    print(f"route-card build: not yet implemented (v0.1-internal)")
    print(f"  evidence: {args.evidence}")
    print(f"  out:      {args.out}")
    return 0


# ---------------------------------------------------------------------------
# Parser construction
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="dip",
        description="DIP SDK v{} -- Deterministic Interface Protocol tools".format(
            __version__
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"dip {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- score ---
    p_score = subparsers.add_parser("score", help="Score a model on a rail")
    p_score.add_argument("--rail", required=True, help="Rail name (e.g. humaneval)")
    p_score.add_argument("--model", required=True, help="Model path or HF repo")
    p_score.add_argument("--prompts", required=True, help="Path to prompt JSONL")
    p_score.add_argument("--out", default="receipts.jsonl", help="Output path")

    # --- audit ---
    p_audit = subparsers.add_parser("audit", help="Audit a route card against rails")
    p_audit.add_argument("--route-card", required=True, help="Route card JSON path")
    p_audit.add_argument("--rails", default="", help="Rails definition YAML path")
    p_audit.add_argument("--out", default="", help="Output report path (markdown)")

    # --- certify ---
    p_certify = subparsers.add_parser(
        "certify", help="Run certification on evidence directory"
    )
    p_certify.add_argument("--route-card", required=True, help="Route card JSON path")
    p_certify.add_argument("--evidence", required=True, help="Evidence directory")
    p_certify.add_argument("--out", default="", help="Output certification JSON path")

    # --- route-card (with nested subcommands) ---
    p_rc = subparsers.add_parser("route-card", help="Route card management")
    rc_sub = p_rc.add_subparsers(dest="rc_command", help="Route card subcommands")

    # route-card validate
    p_rc_validate = rc_sub.add_parser("validate", help="Validate a route card")
    p_rc_validate.add_argument("--card", required=True, help="Route card JSON path")

    # route-card build
    p_rc_build = rc_sub.add_parser("build", help="Build route card from evidence")
    p_rc_build.add_argument("--evidence", required=True, help="Evidence directory")
    p_rc_build.add_argument("--out", default="route_card.json", help="Output path")

    return parser


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: List[str] = None) -> int:
    """Parse arguments and dispatch to the appropriate handler."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "score":
        return _cmd_score(args)
    elif args.command == "audit":
        return _cmd_audit(args)
    elif args.command == "certify":
        return _cmd_certify(args)
    elif args.command == "route-card":
        if not hasattr(args, "rc_command") or args.rc_command is None:
            parser.parse_args(["route-card", "--help"])
            return 0
        if args.rc_command == "validate":
            return _cmd_route_card_validate(args)
        elif args.rc_command == "build":
            return _cmd_route_card_build(args)
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
