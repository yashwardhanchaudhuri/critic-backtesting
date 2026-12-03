"""Reject experiment artifacts from source folders and Git candidates."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_SUFFIXES = {".npz", ".safetensors", ".pt", ".pth", ".ckpt", ".csv", ".jsonl", ".pdf", ".png", ".jpg"}


def main() -> None:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, capture_output=True, check=True,
    )
    paths = {name for name in result.stdout.decode().split("\0") if name}
    forbidden = sorted(name for name in paths if
        (name.startswith("Datasets/") and name != "Datasets/README.md")
        or name.startswith(("Results/", "Paper/", "docs/local_s3/"))
        or (name.startswith("prompts/") and name not in {"prompts/README.md", "prompts/template.yaml.example"})
        or Path(name).suffix.lower() in ARTIFACT_SUFFIXES)
    # Check ignored local files too: artifacts must remain physically separate.
    for folder in ("Results", "Paper"):
        if (ROOT / folder).exists():
            forbidden.append(folder + "/")
    forbidden.extend(str(path.relative_to(ROOT)) for path in (ROOT / "Datasets").iterdir()
                     if path.name != "README.md")
    if forbidden:
        raise ValueError("Experiment artifacts found in the source checkout:\n" + "\n".join(forbidden))
    for probe in ("Datasets/future_benchmark/train.jsonl", "Results/generated/future.csv", "Paper/main.pdf", "prompts/defaults.yaml", "prompts/future.yaml"):
        result = subprocess.run(["git", "check-ignore", "--no-index", "--quiet", probe], cwd=ROOT)
        if result.returncode != 0:
            raise ValueError(f"Missing ignore rule for {probe}")
    print(f"PASS: {len(paths)} Git files/candidates checked; source directories are clear.")


if __name__ == "__main__":
    main()
