from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workspace_paths import ARTIFACT_ROOT
from core.prompts import load_prompts, add_prompt_argument

import argparse
import subprocess
import shlex
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


BASELINES_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BASELINES_ROOT.parent
ADAPTER_DIR = BASELINES_ROOT / "adapters"
METHODS = (
    "reviewer2",
    "reviewer2_gpt54",
    "marg",
    "treereview",
    "deepreview",
    "deepreview_gpt54",
)
ARMS = ("base", "prior")

sys.path.insert(0, str(ADAPTER_DIR))
from common import DEFAULT_ENDPOINTS, read_json, resolve_paper_paths  # noqa: E402


def command_for(
    method: str,
    arm: str,
    paper: dict[str, Any],
    output: Path,
    endpoints: Path,
    reviewer2_stage: str,
    force: bool,
    prompts_file: Path | None = None,
) -> list[str]:
    adapter_name = {
        "reviewer2": "reviewer2.py",
        "reviewer2_gpt54": "reviewer2_gpt54.py",
        "deepreview_gpt54": "deepreview_gpt54.py",
    }.get(method, f"{method}_adapter.py")
    command = [
        sys.executable,
        str(ADAPTER_DIR / adapter_name),
        "--arm",
        arm,
        "--output",
        str(output),
    ]
    if method == "reviewer2":
        command += [
            "--paper-json",
            paper["reviewer2_json"],
            "--endpoints",
            str(endpoints),
            "--stage",
            reviewer2_stage,
        ]
    elif method == "reviewer2_gpt54":
        command += ["--paper-json", paper["reviewer2_json"]]
    elif method == "marg":
        command += ["--paper-text", paper["paper_text"]]
    elif method == "treereview":
        command += [
            "--paper-mmd",
            paper["paper_mmd"],
            "--paper-id",
            paper["paper_id"],
            "--metadata-json",
            paper["metadata_json"],
        ]
    elif method == "deepreview":
        command += ["--paper-text", paper["paper_text"], "--endpoints", str(endpoints)]
    elif method == "deepreview_gpt54":
        command += ["--paper-text", paper["paper_text"]]
    else:
        raise ValueError(method)
    if arm == "prior":
        command += ["--prior-json", paper["prior_json"]]
    if force:
        command.append("--force")
    if prompts_file is not None:
        command += ["--prompts", str(prompts_file.resolve())]
    return command


def run_one(command: list[str], label: str) -> str:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(
            f"{label} failed with exit code {completed.returncode}\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    return label


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate resumable base/+prior method reviews.")
    add_prompt_argument(parser)
    parser.add_argument("--manifest", type=Path, default=ARTIFACT_ROOT / "Datasets/baseline_inputs/pilot_manifest.json")
    parser.add_argument("--run-id", default="cross_method_v1")
    parser.add_argument("--endpoints", type=Path, default=DEFAULT_ENDPOINTS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument(
        "--reviewer2-stage",
        choices=("all", "questions", "review"),
        default="all",
        help="Run Reviewer2 stages separately so its checkpoints can be served sequentially.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--paper-ids", nargs="+", help="Run only the selected manifest paper IDs.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print commands without running models.")
    args = parser.parse_args()
    load_prompts(args.prompts)

    manifest = read_json(args.manifest)
    papers = [resolve_paper_paths(paper) for paper in manifest["papers"]]
    if args.smoke:
        papers = [paper for paper in papers if paper["paper_id"] == manifest["smoke_paper_id"]]
    if args.paper_ids:
        selected = set(args.paper_ids)
        papers = [paper for paper in papers if paper["paper_id"] in selected]
        missing = selected - {paper["paper_id"] for paper in papers}
        if missing:
            parser.error(f"Unknown paper IDs: {', '.join(sorted(missing))}")
    run_dir = ARTIFACT_ROOT / "Results/generated/baselines" / args.run_id
    if not papers:
        parser.error("No selected papers")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("run-id must be a single directory name")
    jobs: list[tuple[list[str], str]] = []
    for paper in papers:
        for method in args.methods:
            for arm in args.arms:
                output = run_dir / "generations" / paper["paper_id"] / method / f"{arm}.json"
                label = f"{paper['paper_id']}:{method}:{arm}"
                jobs.append(
                    (
                        command_for(
                            method,
                            arm,
                            paper,
                            output,
                            args.endpoints,
                            args.reviewer2_stage,
                            args.force,
                            args.prompts,
                        ),
                        label,
                    )
                )

    for command, _ in jobs:
        for flag in ("--paper-json", "--paper-text", "--paper-mmd", "--metadata-json", "--prior-json"):
            if flag in command and not Path(command[command.index(flag) + 1]).is_file():
                parser.error(f"Missing input: {command[command.index(flag) + 1]}")
    if args.dry_run:
        for command, label in jobs:
            print(f"{label}: {shlex.join(command)}")
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, command, label): label for command, label in jobs}
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
