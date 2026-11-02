"""Small shared helpers: project paths, config loading and random seeds."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

# The project root is the folder that contains config.yaml (one level above src/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Read config.yaml into a plain dictionary."""
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    # Remember where the config came from; handy for debugging.
    cfg["_config_path"] = str(cfg_path)
    return cfg


def project_path(*parts: str | Path) -> Path:
    """Build an absolute path inside the project (works from any cwd)."""
    return PROJECT_ROOT.joinpath(*[str(p) for p in parts])


def set_seed(seed: int = 42) -> None:
    """Fix every random source we use, so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is only needed from build step 3 onwards
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)  # CPU default kernels are fine
    except ImportError:
        pass


def derive_host_type(host: str, rules: list[dict] | None, default: str = "other") -> str:
    """Map a host name to a host type using the first matching substring rule.

    `rules` comes from config.yaml and looks like
        [{"pattern": "mail", "type": "mail_server"}, ...]
    """
    if not rules:
        return default
    name = str(host).lower()
    for rule in rules:
        if str(rule["pattern"]).lower() in name:
            return rule["type"]
    return default


# ----------------------------------------------------------------------
# Disk-space helpers
# ----------------------------------------------------------------------
# This laptop has limited free space, so every download/extraction step
# checks the disk first and refuses to run if it would fill it up.

MIN_FREE_BYTES = 2 * 1024**3  # never leave less than 2 GB free


def human(n_bytes: float) -> str:
    """Format a byte count as a short human-readable string."""
    n = float(n_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} PB"


def free_space(path: str | Path | None = None) -> int:
    """Free bytes on the filesystem that holds `path` (default: project)."""
    import shutil

    target = Path(path) if path else PROJECT_ROOT
    while not target.exists():  # a path that does not exist yet: walk up
        target = target.parent
    return shutil.disk_usage(target).free


def print_disk_status(path: str | Path | None = None) -> int:
    """Print and return the free space. Call this before any big operation."""
    free = free_space(path)
    print(f"[disk] free space: {human(free)}")
    return free


def check_space(needed_bytes: int, path: str | Path | None = None, what: str = "operation") -> None:
    """Abort if `needed_bytes` would leave less than MIN_FREE_BYTES free.

    Raises RuntimeError instead of continuing, so no script can silently
    fill the disk.
    """
    free = print_disk_status(path)
    remaining = free - int(needed_bytes)
    print(
        f"[disk] {what} needs about {human(needed_bytes)} "
        f"-> {human(remaining)} would remain"
    )
    if remaining < MIN_FREE_BYTES:
        raise RuntimeError(
            f"STOP: {what} would leave only {human(max(remaining, 0))} free, "
            f"which is below the {human(MIN_FREE_BYTES)} safety margin.\n"
            f"Free up space (or choose a smaller download) and try again."
        )


def dir_size(path: str | Path) -> int:
    """Total size in bytes of everything under `path`."""
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        return root.stat().st_size
    total = 0
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total
