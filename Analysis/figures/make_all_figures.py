#!/usr/bin/env python3
"""Regenerate all critique study figures from current run artifacts."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FIGURE_SCRIPTS_DIR = Path(__file__).resolve().parent


def run(script: str) -> None:
    path = FIGURE_SCRIPTS_DIR / script
    print(f"\n=== {script} ===")
    subprocess.run([sys.executable, str(path)], check=True, cwd=FIGURE_SCRIPTS_DIR)


def main() -> None:
    run("make_fig_backtest_protocol.py")
    run("make_fig_methodology.py")
    run("make_fig_results_summary.py")
    run("make_fig_supplementary.py")


if __name__ == "__main__":
    main()
