"""Crash-resilient partial-score writing for cloud launchers.

Phase 16 showed that a candidate process can die mid-rail while still leaving
valuable completed-stage evidence. Launchers should therefore persist the same
partial-score contract through one shared helper instead of hand-rolling JSON
writes in every script.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, MutableMapping, Optional


def write_partial_score(path: Path, payload: MutableMapping[str, Any]) -> None:
    """Write ``payload`` as deterministic JSON using same-directory replace.

    ``os.replace`` preserves the last complete partial score if a process dies
    during serialization. That is preferable to a half-written JSON file at the
    exact moment a cloud run is already failing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


class PartialScoreWriter:
    """Small mutable wrapper around a launcher ``partial_score.json`` payload."""

    def __init__(self, path: Path, payload: MutableMapping[str, Any]) -> None:
        self.path = path
        self.payload = payload

    def write(self) -> None:
        write_partial_score(self.path, self.payload)

    def append_stage(self, stage: str) -> None:
        stages = self.payload.setdefault("stages_completed", [])
        if not isinstance(stages, list):
            raise TypeError("partial score field 'stages_completed' must be a list")
        stages.append(stage)
        self.write()

    def set_field(self, key: str, value: Any) -> None:
        self.payload[key] = value
        self.write()

    def set_acquisition_score(
        self,
        suite_id: str,
        score: Optional[float],
        *,
        category_filter: Optional[list[str]] = None,
    ) -> None:
        acquisition = self.payload.setdefault("acquisition", {})
        if not isinstance(acquisition, dict):
            raise TypeError("partial score field 'acquisition' must be a mapping")
        acquisition[suite_id] = score
        if category_filter is not None:
            filters = self.payload.setdefault("acquisition_filters", {})
            if not isinstance(filters, dict):
                raise TypeError(
                    "partial score field 'acquisition_filters' must be a mapping"
                )
            filters[suite_id] = list(category_filter)
        self.write()
