"""Security checks for downloaded model checkpoints.

Before any checkpoint is loaded into PyTorch, it must pass the safety checks
defined here.  The primary concerns are:

1. **Unsafe weight formats** (``.bin``, ``.pt``, ``.pth``, ``.ckpt``) can
   execute arbitrary code on load.  We prefer ``safetensors``.
2. **``trust_remote_code``** allows a model card to ship arbitrary Python
   that ``transformers`` will import and execute.
3. **Stowaway executables** -- ``.py``, ``.sh``, ``.exe`` etc. -- inside a
   model directory are a red flag.
4. **``auto_map`` keys** in ``config.json`` instruct ``transformers`` to
   import custom classes at load time, which is another code-execution
   vector.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

# Extensions that indicate executable/importable code.
_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyc",
        ".pyd",
        ".pyx",
        ".sh",
        ".bash",
        ".zsh",
        ".ps1",
        ".bat",
        ".cmd",
        ".vbs",
        ".js",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
    }
)

# Unsafe checkpoint extensions that can run code on load.
_UNSAFE_WEIGHT_EXTENSIONS: frozenset[str] = frozenset(
    {".bin", ".pt", ".pth", ".ckpt"}
)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def check_model_safety(
    model_path: str,
    trust_remote_code: bool = False,
) -> Tuple[bool, List[str]]:
    """Run all safety checks on a model directory.

    Parameters
    ----------
    model_path:
        Path to the model directory (or a single file, in which case only
        format checks apply).
    trust_remote_code:
        If ``True`` the caller has opted in to running remote code.  A
        warning is still emitted but it does not by itself cause a failure.

    Returns
    -------
    (safe, warnings):
        ``safe`` is ``True`` only if no hard failures are found.  *warnings*
        lists every concern, whether hard or soft.
    """
    root = Path(model_path)
    warnings: List[str] = []
    safe = True

    if not root.exists():
        return False, [f"Path does not exist: {model_path}"]

    # -- trust_remote_code advisory ------------------------------------
    if trust_remote_code:
        warnings.append(
            "trust_remote_code=True: custom code from the model author "
            "will be executed during loading."
        )

    # -- Unsafe weight formats -----------------------------------------
    if not validate_safetensors_only(model_path):
        warnings.append(
            "Checkpoint contains unsafe weight files (.bin/.pt/.pth/.ckpt). "
            "Prefer safetensors format to avoid arbitrary-code-execution risk."
        )
        safe = False

    # -- Executable / code files ---------------------------------------
    code_files = scan_for_code_files(model_path)
    if code_files:
        warnings.append(
            f"Model directory contains {len(code_files)} potentially "
            f"dangerous file(s): {', '.join(code_files[:10])}"
        )
        safe = False

    # -- auto_map in config.json ---------------------------------------
    auto_map_warnings = _check_auto_map(root)
    if auto_map_warnings:
        warnings.extend(auto_map_warnings)
        if not trust_remote_code:
            safe = False

    return safe, warnings


def validate_safetensors_only(model_path: str) -> bool:
    """Return ``True`` if the checkpoint uses safetensors *exclusively*.

    Conditions for ``True``:
    *   At least one ``.safetensors`` file exists.
    *   Zero unsafe weight files (``.bin``, ``.pt``, ``.pth``, ``.ckpt``)
        are present.

    Returns ``False`` for non-existent paths or empty directories.
    """
    root = Path(model_path)
    if not root.exists():
        return False

    paths = [root] if root.is_file() else list(root.rglob("*"))

    has_safetensors = False
    for p in paths:
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix == ".safetensors":
            has_safetensors = True
        if suffix in _UNSAFE_WEIGHT_EXTENSIONS:
            return False

    return has_safetensors


def scan_for_code_files(model_path: str) -> List[str]:
    """Return paths of potentially dangerous files inside *model_path*.

    Scans recursively.  Returns paths relative to *model_path* for
    readability.  Returns an empty list if the path does not exist.
    """
    root = Path(model_path)
    if not root.exists():
        return []

    found: List[str] = []
    items = [root] if root.is_file() else root.rglob("*")
    for p in items:
        if p.is_file() and p.suffix.lower() in _CODE_EXTENSIONS:
            try:
                found.append(str(p.relative_to(root)))
            except ValueError:
                found.append(str(p))

    return sorted(found)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _check_auto_map(root: Path) -> List[str]:
    """Warn if ``config.json`` contains ``auto_map`` entries.

    ``auto_map`` tells ``transformers`` to import custom Python classes
    at load time -- functionally equivalent to ``trust_remote_code``.
    """
    config_path = root / "config.json" if root.is_dir() else None
    if config_path is None or not config_path.is_file():
        return []

    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return [f"Could not parse {config_path} -- manual review recommended."]

    auto_map = cfg.get("auto_map")
    if not auto_map:
        return []

    entries = (
        ", ".join(sorted(auto_map.keys()))
        if isinstance(auto_map, dict)
        else str(auto_map)
    )
    return [
        f"config.json contains 'auto_map' entries ({entries}). "
        "These cause transformers to import custom code at load time. "
        "Equivalent to trust_remote_code=True."
    ]
