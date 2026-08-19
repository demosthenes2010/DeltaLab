"""Cloud bootstrap utilities — runs on the GPU instance, not on the laptop.

This module exists because the `vastai/pytorch:cuda-12.6.3-auto` base image
ships PyTorch + CUDA but does NOT pre-install some libraries that
``transformers >= 4.55`` hard-requires when ``AutoModelForCausalLM.from_pretrained``
is called with ``device_map`` (which all our cloud orchestrators do via
``delta_lab.eval_runner.load_model_for_eval``).

History: 2026-05-05 P13 ~T+5h, T3-RETRY-002's first cloud run crashed at
Phase 1 GSM8K eval with ``ValueError(... requires accelerate ...)``. Fixed
in place by SSH-installing accelerate and restarting the pipeline. To
prevent this class from recurring, every cloud orchestrator should call
``ensure_runtime_dependencies()`` at the top of ``main()``.

Idempotent by construction: a successful import returns immediately. The
import probe + pip install is much cheaper than a 30-minute crash + tear
down + relaunch.

Schema (2026-05-06 refactor): ``REQUIRED_PACKAGES`` is now a list of
``RequiredPackage`` dataclass instances rather than mixed 2-tuple/3-tuple
shapes. The dataclass eliminates positional ambiguity ("which one was the
3-tuple?") and gives us a typed extension point for future per-package
flags (e.g. ``post_install_purge_submodules``). For backward compatibility,
``ensure_runtime_dependencies`` still accepts a list containing tuples,
dataclass instances, or both — tuples are coerced to dataclasses on the
fly via ``RequiredPackage.from_any``.
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, Union


@dataclass(frozen=True)
class RequiredPackage:
    """Specification for a Python package that must be importable on cloud.

    Attributes
    ----------
    import_name : str
        The name passed to ``__import__`` to verify availability (e.g.
        ``"typing_extensions"``).
    pip_spec : str
        The argument passed to ``pip install`` (e.g.
        ``"typing_extensions>=4.12"``). Should pin a version floor with
        ``>=`` or ``==``; otherwise stale pre-installed versions slip
        through silently.
    force_install : bool, default False
        When True, ``pip install`` runs unconditionally regardless of
        whether the import probe succeeds. Use for packages where the
        installed-but-wrong-version case matters (e.g.
        ``transformers>=5.7.0`` for gemma4 architecture support — the
        probe-import on transformers 5.2.0 succeeds but loading
        ``google/gemma-4-e4b`` crashes).
    purge_submodules : bool, default True when force_install else False
        After install, also remove ``import_name.*`` entries from
        ``sys.modules`` before the re-import probe. The bare
        ``del sys.modules[import_name]`` purges only the top-level
        entry; submodules (e.g. ``pydantic.internal._fields``) cache
        bindings to upstream deps at first-import time and persist
        through a top-level-only purge. Wave 1.A 008 catch (2026-05-06):
        even after upgrading typing_extensions, pydantic.internal still
        held the old ``Sentinel`` reference. Default behavior follows
        ``force_install`` — when we're upgrading on purpose, we want a
        full re-import.
    note : str, default ""
        Free-form documentation field (not consumed by the runtime).
        Surfaces in introspection / debugging.
    """

    import_name: str
    pip_spec: str
    force_install: bool = False
    purge_submodules: bool | None = None
    note: str = ""

    @property
    def effective_purge_submodules(self) -> bool:
        """Resolve the ``purge_submodules`` default-tied-to-force_install."""
        if self.purge_submodules is not None:
            return self.purge_submodules
        return self.force_install

    @classmethod
    def from_any(
        cls,
        entry: "RequiredPackage | Sequence",
    ) -> "RequiredPackage":
        """Coerce a tuple OR a RequiredPackage into a RequiredPackage.

        Tuple shapes accepted (backward compatibility):
          - ``(import_name, pip_spec)``                       — force_install=False
          - ``(import_name, pip_spec, force_install)``        — explicit flag

        Anything else is a TypeError with a clear message.
        """
        if isinstance(entry, RequiredPackage):
            return entry
        if isinstance(entry, (tuple, list)):
            if len(entry) == 2:
                import_name, pip_spec = entry
                return cls(import_name=import_name, pip_spec=pip_spec)
            if len(entry) == 3:
                import_name, pip_spec, force_install = entry
                return cls(
                    import_name=import_name,
                    pip_spec=pip_spec,
                    force_install=bool(force_install),
                )
            raise TypeError(
                f"RequiredPackage tuple must be 2 or 3 elements; "
                f"got {len(entry)}: {entry!r}"
            )
        raise TypeError(
            f"Unsupported package spec type {type(entry).__name__}: "
            f"{entry!r}. Pass a RequiredPackage or a 2/3-tuple."
        )


REQUIRED_PACKAGES: list[RequiredPackage] = [
    # ORDER MATTERS: typing_extensions BEFORE pydantic (pydantic 2.x's
    # `Sentinel` symbol comes from typing_extensions; if pydantic is
    # upgraded first against an OLD typing_extensions, pydantic install
    # reports OK but the import fails at runtime). CLOUD-FIRE-SH8-007
    # ledger 2026-05-06 (~22 min cloud-side debug; manual fix required).
    #
    # 2026-05-06 (post Wave 1.A 008 — third consecutive bite):
    # The reorder alone was insufficient. Pydantic's submodules
    # (pydantic.internal._fields, etc.) cache typing_extensions.Sentinel at
    # import time and `del sys.modules['pydantic']` only purges the top-level
    # entry, leaving stale bindings in submodules. Two compounding fixes:
    #   (a) pydantic is now force_install so its pip install runs AFTER
    #       typing_extensions's upgrade completes (re-resolves bindings);
    #   (b) force_install branch now purges ALL ``pkg.*`` entries from
    #       sys.modules before re-import, not just ``pkg``.
    RequiredPackage(
        import_name="typing_extensions",
        pip_spec="typing_extensions>=4.12",
        force_install=True,
        note=(
            "Required by pydantic 2.x runtime (`Sentinel` symbol). "
            "vastai/pytorch:latest can ship OLD typing_extensions that "
            "pydantic imports against successfully at install time but "
            "fails at runtime. force_install=True ensures upgrade fires "
            "regardless of probe."
        ),
    ),
    RequiredPackage(
        import_name="accelerate",
        pip_spec="accelerate>=0.26.0",
        note=(
            "Required by transformers>=4.55 when AutoModelForCausalLM is "
            "loaded with `device_map=`. T3-RETRY-002 P13 ~T+5h discovery."
        ),
    ),
    RequiredPackage(
        import_name="pydantic",
        pip_spec="pydantic>=2.0",
        force_install=True,
        note=(
            "Used by delta_lab.modification_manifest schema validation. "
            "vastai/pytorch:cuda-12.6.3-auto does not pre-install. "
            "T1-OLMO-CLOUD-V2 P13 ~T+5h+30min discovery (manifested at "
            "Phase 0.5 import time). MUST come AFTER typing_extensions. "
            "force_install=True since 2026-05-06 — see Wave 1.A 008 "
            "ledger note. purge_submodules defaults to True (because "
            "force_install) so pydantic.internal etc. re-import cleanly."
        ),
    ),
    RequiredPackage(
        import_name="transformers",
        pip_spec="transformers>=5.7.0,<6",
        force_install=True,
        note=(
            "Required for gemma4 architecture support (Gemma E4B Phase "
            "0.5). vastai/pytorch:latest may ship an older version where "
            "the probe-import succeeds but loading google/gemma-4-e4b "
            "crashes with 'model type gemma4 not recognized'. "
            "CLOUD-FIRE-WAVE-1A-1B-002 catch 2026-05-06."
        ),
    ),
]


def _purge_package_from_sys_modules(import_name: str) -> int:
    """Remove ``import_name`` and all ``import_name.*`` entries from sys.modules.

    Returns the number of entries purged. This is the deeper fix for the
    typing_extensions/pydantic ordering bite that hit 3 consecutive cloud
    fires (Wave 1.B 004, SH-8 007, Wave 1.A 008): even after upgrading
    typing_extensions, pydantic's submodules cached old ``Sentinel`` bindings
    at import time. ``del sys.modules['pydantic']`` purges only the
    top-level; the submodule bindings persist. Sweeping ``pkg.*`` forces a
    clean re-import that re-resolves all dotted imports against the
    upgraded dependency.
    """
    prefix = f"{import_name}."
    keys = [k for k in sys.modules if k == import_name or k.startswith(prefix)]
    for k in keys:
        del sys.modules[k]
    return len(keys)


def _venv_pip() -> str:
    """Find the venv pip on the cloud instance (fallback to PATH `pip`)."""
    venv_pip = Path("/venv/main/bin/pip")
    if venv_pip.exists():
        return str(venv_pip)
    return "pip"


def ensure_runtime_dependencies(
    packages: Iterable[Union[RequiredPackage, Sequence]] | None = None,
    *,
    verbose: bool = True,
) -> dict[str, str]:
    """Probe-then-install missing runtime deps.

    Args:
        packages: List of ``RequiredPackage`` instances OR backward-compatible
            ``(import_name, pip_spec)`` / ``(import_name, pip_spec, force_install)``
            tuples. Tuples are coerced via ``RequiredPackage.from_any``.
            Defaults to ``REQUIRED_PACKAGES``. When ``force_install`` is True,
            the pip install runs unconditionally (idempotent + fast if already
            satisfied); useful when version constraints matter (probe-import
            succeeds on wrong version, e.g. transformers>=5.7.0 for gemma4).
        verbose: If True (default), prints status to stdout for log capture.

    Returns:
        Mapping of import name to "ok" / "installed" / "upgraded" /
        "FAILED:<error>".
    """
    if packages is None:
        packages = REQUIRED_PACKAGES

    pip_path = _venv_pip()
    status: dict[str, str] = {}

    for entry in packages:
        pkg = RequiredPackage.from_any(entry)
        import_name = pkg.import_name
        pip_spec = pkg.pip_spec
        force_install = pkg.force_install

        if not force_install:
            try:
                __import__(import_name)
                status[import_name] = "ok"
                if verbose:
                    print(
                        f"[cloud_bootstrap] {import_name} already installed",
                        flush=True,
                    )
                continue
            except ImportError:
                pass
        else:
            if verbose:
                print(
                    f"[cloud_bootstrap] {import_name} force_install=True; "
                    f"running pip install {pip_spec} regardless of probe ...",
                    flush=True,
                )

        if verbose and not force_install:
            print(
                f"[cloud_bootstrap] {import_name} missing; installing {pip_spec} "
                f"via {pip_path} ...",
                flush=True,
            )
        result = subprocess.run(
            [pip_path, "install", "-q", "-U", pip_spec],
            capture_output=True,
            text=True,
        )
        # Force re-import (clear cached failures or stale module).
        # On force_install (or explicit purge_submodules=True), purge the
        # WHOLE package tree (pkg + pkg.*) so submodules can't hold stale
        # references to the old version of an upgraded transitive dep
        # (e.g. pydantic.internal._fields caching
        # typing_extensions.Sentinel from a pre-upgrade import).
        if pkg.effective_purge_submodules:
            n_purged = _purge_package_from_sys_modules(import_name)
            if verbose and n_purged > 1:
                print(
                    f"[cloud_bootstrap] purged {n_purged} cached "
                    f"{import_name}.* entries from sys.modules before "
                    f"re-import",
                    flush=True,
                )
        elif import_name in sys.modules:
            del sys.modules[import_name]

        try:
            __import__(import_name)
            status[import_name] = "upgraded" if force_install else "installed"
            if verbose:
                action = "upgrade" if force_install else "install"
                print(
                    f"[cloud_bootstrap] {import_name} {action} OK",
                    flush=True,
                )
        except ImportError as e:
            status[import_name] = f"FAILED:{e}"
            if verbose:
                print(
                    f"[cloud_bootstrap] {import_name} install FAILED: {e}\n"
                    f"  pip stdout: {result.stdout!r}\n"
                    f"  pip stderr: {result.stderr!r}",
                    flush=True,
                )
            raise

    return status


__all__ = [
    "RequiredPackage",
    "REQUIRED_PACKAGES",
    "ensure_runtime_dependencies",
    "_purge_package_from_sys_modules",
]
