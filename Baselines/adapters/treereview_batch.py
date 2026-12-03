from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from common import read_json, write_json, resolve_paper_paths, load_prompts, add_prompt_argument, check_cached_prompts
from treereview_adapter import ContextRanker, REPO_ROOT, run


BASELINES_ROOT = Path(__file__).resolve().parents[1]


class SharedContextRanker:
    """Load one official ranker and serialize access to its mutable model state."""

    def __init__(self) -> None:
        self._ranker = ContextRanker()
        self._lock = threading.Lock()

    def rank_chunks(self, chunks: list[str], question: str, top_k: int = 5) -> list[str]:
        with self._lock:
            return self._ranker.rank_chunks(chunks, question, top_k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run concurrent TreeReview pipelines with one persistent context ranker."
    )
    add_prompt_argument(parser)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arms", nargs="+", choices=("base", "prior"), default=["base", "prior"])
    parser.add_argument("--paper-ids", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument(
        "--prior-infusion",
        choices=("planning", "throughout"),
        default="planning",
    )
    parser.add_argument(
        "--seed-planning-from-run-id",
        help="Reuse prior-conditioned question trees while rerunning all answer stages.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def job_args(
    paper: dict[str, Any],
    arm: str,
    output: Path,
    config: Path,
    force: bool,
    prior_infusion: str,
    planning_checkpoint_source: Path | None,
    prompts_file: Path | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        paper_mmd=Path(paper["paper_mmd"]),
        paper_id=paper["paper_id"],
        metadata_json=Path(paper["metadata_json"]) if paper.get("metadata_json") else None,
        arm=arm,
        prior_json=Path(paper["prior_json"]) if arm == "prior" else None,
        output=output,
        force=force,
        config=config,
        prior_infusion=prior_infusion,
        planning_checkpoint_source=planning_checkpoint_source,
        prompts=prompts_file,
    )


def reset_planning_checkpoint(source: Path, target: Path) -> None:
    state = read_json(source)

    def reset_node(node: dict[str, Any]) -> dict[str, Any]:
        node["children"] = [
            reset_node(child)
            for child in node.get("children", [])
            if not child.get("is_follow_up", False)
        ]
        node["answer"] = None
        node["answer_list"] = []
        node["processed"] = False
        return node

    state["root_node"] = reset_node(state["root_node"])
    state["current_stage"] = "answering"
    state["build_stack"] = []
    state["answer_stack"] = []
    write_json(target, state)


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    fingerprint = prompts.fingerprint("baseline")
    papers = [resolve_paper_paths(paper) for paper in read_json(args.manifest)["papers"]]
    if args.paper_ids:
        selected = set(args.paper_ids)
        papers = [paper for paper in papers if paper["paper_id"] in selected]
        missing = selected - {paper["paper_id"] for paper in papers}
        if missing:
            raise ValueError(f"Unknown paper IDs: {', '.join(sorted(missing))}")

    jobs: list[tuple[argparse.Namespace, str]] = []
    for paper in papers:
        for arm in args.arms:
            output = (
                ARTIFACT_ROOT
                / "Results/generated/baselines"
                / args.run_id
                / "generations"
                / paper["paper_id"]
                / "treereview"
                / f"{arm}.json"
            )
            if output.exists() and not args.force:
                check_cached_prompts(read_json(output), fingerprint)
                continue
            checkpoint_source = None
            checkpoint = output.with_suffix(output.suffix + ".checkpoint.json")
            if (
                arm == "prior"
                and args.seed_planning_from_run_id
                and not checkpoint.exists()
            ):
                checkpoint_source = (
                    ARTIFACT_ROOT
                    / "Results/generated/baselines"
                    / args.seed_planning_from_run_id
                    / "generations"
                    / paper["paper_id"]
                    / "treereview"
                    / "prior.json.checkpoint.json"
                )
                if not checkpoint_source.exists():
                    raise FileNotFoundError(checkpoint_source)
                source_context = checkpoint_source.with_suffix(checkpoint_source.suffix + ".prompts.json")
                check_cached_prompts(read_json(source_context) if source_context.exists() else {}, fingerprint)
                reset_planning_checkpoint(checkpoint_source, checkpoint)
                write_json(checkpoint.with_suffix(checkpoint.suffix + ".prompts.json"), {"prompt_sha256": fingerprint})
            label = f"{paper['paper_id']}:treereview:{arm}"
            jobs.append(
                (
                    job_args(
                        paper,
                        arm,
                        output,
                        args.config,
                        args.force,
                        args.prior_infusion,
                        checkpoint_source,
                        args.prompts,
                    ),
                    label,
                )
            )

    if not jobs:
        print("All selected TreeReview outputs already exist.")
        return

    ranker = SharedContextRanker()
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {
            pool.submit(run, adapter_args, ranker): label for adapter_args, label in jobs
        }
        for future in as_completed(futures):
            label = futures[future]
            future.result()
            print(label, flush=True)


if __name__ == "__main__":
    main()
