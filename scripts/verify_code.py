"""Check Python and shell syntax without importing inference dependencies."""

import ast
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, capture_output=True, check=True,
    )
    paths = sorted({name for name in result.stdout.decode().split("\0") if name})
    checked = 0
    for name in paths:
        path = ROOT / name
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=name)
            checked += 1
        elif path.suffix == ".sh":
            subprocess.run(["bash", "-n", str(path)], check=True)
            checked += 1
    print(f"PASS: syntax checked for {checked} source files.")


if __name__ == "__main__":
    main()
