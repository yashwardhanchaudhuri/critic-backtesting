"""Locations of experiment inputs and outputs outside the source checkout."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = Path(
    os.environ.get("CRITIC_ARTIFACT_DIR", PROJECT_ROOT.parent / "research-artifacts" / "critic-backtesting")
).expanduser().resolve()
if ARTIFACT_ROOT.is_relative_to(PROJECT_ROOT):
    raise ValueError("CRITIC_ARTIFACT_DIR must point outside the source checkout")


def artifact_path(path: str | Path) -> Path:
    """Resolve an absolute path or a path relative to the artifact directory."""
    return ARTIFACT_ROOT / Path(path).expanduser()
