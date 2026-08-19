"""Remote execution utilities for cloud deployment.

Addresses recurring deployment issues across P17, P19, P20, and P21:
  - stdout buffering during nohup/redirect execution
  - GPU VRAM requirement validation
  - standard launch command templates

Usage in experiment scripts::

    from delta_lab.remote_utils import setup_unbuffered_output, preflight_gpu_check
    setup_unbuffered_output()
    preflight_gpu_check("8b_bf16")
"""
from __future__ import annotations

import functools
import sys
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Issue 1: Python stdout buffering on remote runs
# ---------------------------------------------------------------------------

def setup_unbuffered_output() -> None:
    """Force unbuffered stdout for remote/nohup execution monitoring.

    When Python stdout is redirected to a file (e.g., via nohup), output
    is block-buffered by default.  This means progress messages only
    appear in chunks, making it impossible to monitor long-running cloud
    experiments in real time.

    Call this near the top of every experiment script, after imports but
    before any heavy work.  It patches ``builtins.print`` so ALL print
    calls throughout the process (including from imported libraries like
    ``delta_lab``) flush immediately.

    The PYTHONUNBUFFERED=1 environment variable is the primary defense
    (set it in the launch command).  This function is belt-and-suspenders
    for scripts that forget the env var.

    No-op when stdout is a TTY (interactive terminal).
    """
    if sys.stdout.isatty():
        return
    import builtins
    builtins.print = functools.partial(print, flush=True)  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Issue 3: VRAM requirements
# ---------------------------------------------------------------------------

#: Known VRAM requirements for common model configurations.
#: ``model`` = approximate model weight size in GB.
#: ``overhead`` = transformers caching allocator warmup + KV cache + activations.
#: ``total`` = minimum safe GPU VRAM.
#: ``minimum_gpu`` = cheapest GPU that meets the requirement.
VRAM_REQUIREMENTS: Dict[str, Dict[str, Any]] = {
    "8b_bf16": {
        "model": 15,
        "overhead": 15,
        "total": 32,
        "minimum_gpu": "A40 / L40 / V100-32GB",
    },
    "8b_fp32": {
        "model": 30,
        "overhead": 15,
        "total": 48,
        "minimum_gpu": "A100-80GB / H100",
    },
    "70b_bf16": {
        "model": 130,
        "overhead": 30,
        "total": 160,
        "minimum_gpu": "2x A100-80GB / 2x H100",
    },
}

#: Standard cloud launch command template.
#: PYTHONUNBUFFERED=1 is the primary defense against stdout buffering.
CLOUD_LAUNCH_TEMPLATE = (
    "PYTHONUNBUFFERED=1 nohup python3 {script} > {log} 2>&1 &"
)


def preflight_gpu_check(
    config_key: str,
    *,
    warn_only: bool = True,
) -> Optional[str]:
    """Check whether the current GPU has enough VRAM for the given config.

    Parameters
    ----------
    config_key:
        Key into :data:`VRAM_REQUIREMENTS`, e.g. ``"8b_bf16"``.
    warn_only:
        If True (default), print a warning and return the message.
        If False, raise RuntimeError when VRAM is insufficient.

    Returns
    -------
    None if the check passes or if no GPU / no torch is available.
    A warning string if VRAM is insufficient and ``warn_only=True``.

    Raises
    ------
    RuntimeError
        If VRAM is insufficient and ``warn_only=False``.
    """
    req = VRAM_REQUIREMENTS.get(config_key)
    if req is None:
        msg = (
            f"[preflight_gpu_check] Unknown config key '{config_key}'. "
            f"Known keys: {sorted(VRAM_REQUIREMENTS.keys())}"
        )
        if warn_only:
            print(msg)
            return msg
        raise ValueError(msg)

    try:
        import torch
    except ImportError:
        return None

    if not torch.cuda.is_available():
        return None

    # Get VRAM of the first visible GPU in GB.
    device = torch.cuda.current_device()
    total_vram_bytes = torch.cuda.get_device_properties(device).total_memory
    total_vram_gb = total_vram_bytes / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(device)

    required_gb = req["total"]
    if total_vram_gb >= required_gb:
        return None

    msg = (
        f"[preflight_gpu_check] VRAM insufficient for '{config_key}': "
        f"detected {gpu_name} with {total_vram_gb:.1f} GB, "
        f"but {required_gb} GB required "
        f"(model ~{req['model']} GB + overhead ~{req['overhead']} GB). "
        f"Minimum recommended GPU: {req['minimum_gpu']}."
    )
    if warn_only:
        print(f"WARNING: {msg}")
        return msg
    raise RuntimeError(msg)
