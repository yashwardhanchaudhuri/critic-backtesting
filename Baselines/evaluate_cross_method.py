from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workspace_paths import ARTIFACT_ROOT
from core.prompts import PromptCatalog, load_prompts, add_prompt_argument, check_cached_prompts

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import yaml


BASELINES_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BASELINES_ROOT.parent
EXPERIMENT_DIR = REPO_ROOT / "Method" / "AGIP"
for path in (REPO_ROOT, EXPERIMENT_DIR, BASELINES_ROOT / "adapters"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common import read_json, write_json, resolve_paper_paths  # noqa: E402
from core.llm_provider import LLMProvider, clear_usage_context, set_usage_context  # noqa: E402
from issue_matrix_pipeline import extract_json_object  # noqa: E402
from persona_ablation_evaluate import bootstrap_ci, paired_test  # noqa: E402


METHODS = ("reviewer2", "marg", "treereview", "deepreview")
ARMS = ("base", "prior")
STATUS_WEIGHT = {"Caught": 1.0, "Partial": 0.5, "Missed": 0.0}




def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def api_key(config: dict[str, Any]) -> str:
    return os.environ.get("OPENAI_API_KEY", "") or config.get("api_keys", {}).get("openai", "")


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(as_text(item) for item in value)
    if isinstance(value, dict):
        return "\n".join(f"{key}: {as_text(item)}" for key, item in value.items())
    return str(value)


def clipped(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[...TRUNCATED...]\n{text[-half:]}"


def run_path(run_dir: Path, paper_id: str, method: str, arm: str) -> Path:
    return run_dir / "generations" / paper_id / method / f"{arm}.json"


def load_review(run_dir: Path, paper_id: str, method: str, arm: str) -> str:
    artifact = read_json(run_path(run_dir, paper_id, method, arm))
    return as_text(artifact["review"])


def blinded_sources(run_dir: Path, paper: dict[str, Any], max_chars: int) -> tuple[list[dict[str, str]], dict[str, str]]:
    identities = [(method, arm) for method in METHODS for arm in ARMS]
    rng = random.Random(int(hashlib.sha256(paper["paper_id"].encode()).hexdigest()[:16], 16))
    rng.shuffle(identities)
    sources: list[dict[str, str]] = []
    mapping: dict[str, str] = {}
    for index, (method, arm) in enumerate(identities, 1):
        slot = f"R{index}"
        mapping[slot] = f"{method}:{arm}"
        sources.append(
            {
                "slot": slot,
                "review": clipped(load_review(run_dir, paper["paper_id"], method, arm), max_chars),
            }
        )
    return sources, mapping


def make_union(
    paper: dict[str, Any],
    *,
    run_dir: Path,
    judge: LLMProvider,
    max_review_chars: int,
    force: bool,
    prompts: PromptCatalog | None = None,
) -> Path:
    prompts = prompts or load_prompts()
    target = run_dir / "frozen_unions" / f"{paper['paper_id']}.json"
    if target.exists() and not force:
        check_cached_prompts(read_json(target), prompts.fingerprint("pooled_judge"))
        return target

    existing = read_json(Path(paper["baseline_matrix_path"]))
    existing_topics = [
        {"topic": issue["topic"], "severity": issue["severity"]}
        for issue in existing["issues"]
    ]
    sources, mapping = blinded_sources(run_dir, paper, max_review_chars)
    user = (
        prompts.render("pooled_judge.union_user", title=paper["title"], existing_topics=json.dumps(existing_topics, ensure_ascii=False), sources=json.dumps(sources, ensure_ascii=False))
    )
    raw = judge.complete(system=prompts.render("pooled_judge.union_system"), user=user, call_label="cross_method_union")
    union = extract_json_object(raw)
    issues = union.get("issues")
    if not isinstance(issues, list) or not issues:
        raise ValueError(f"Empty union for {paper['paper_id']}")
    for index, issue in enumerate(issues, 1):
        issue["issue_id"] = f"I{index:03d}"
        if issue.get("severity") not in {"core", "major", "minor"}:
            raise ValueError(f"Invalid severity in {paper['paper_id']}: {issue.get('severity')}")
    write_json(
        target,
        {
            "paper_id": paper["paper_id"],
            "prompt_sha256": prompts.fingerprint("pooled_judge"),
            "title": paper["title"],
            "frozen_at": datetime.now(timezone.utc).isoformat(),
            "construction": "Existing four-source union augmented by all eight blinded method arms.",
            "blinded_source_mapping": mapping,
            "issues": issues,
        },
    )
    return target


def slot_mapping(paper_id: str, method: str) -> dict[str, str]:
    digest = hashlib.sha256(f"{paper_id}:{method}".encode()).digest()
    return {"S1": "base", "S2": "prior"} if digest[0] % 2 == 0 else {"S1": "prior", "S2": "base"}


def validate_scores(scores: dict[str, Any], issue_ids: list[str]) -> None:
    rows = scores.get("issues")
    if not isinstance(rows, list) or [row.get("issue_id") for row in rows] != issue_ids:
        raise ValueError("Judge did not return every frozen issue in the supplied order.")
    for row in rows:
        for slot in ("s1", "s2"):
            if row.get(slot, {}).get("status") not in STATUS_WEIGHT:
                raise ValueError(f"Invalid status for {row.get('issue_id')} {slot}.")


def score_method(
    paper: dict[str, Any],
    method: str,
    *,
    run_dir: Path,
    judge: LLMProvider,
    max_review_chars: int,
    force: bool,
    prompts: PromptCatalog | None = None,
) -> Path:
    prompts = prompts or load_prompts()
    target = run_dir / "judgements" / paper["paper_id"] / f"{method}.json"
    if target.exists() and not force:
        check_cached_prompts(read_json(target), prompts.fingerprint("pooled_judge"))
        return target
    frozen = read_json(run_dir / "frozen_unions" / f"{paper['paper_id']}.json")
    issues = [
        {
            "issue_id": issue["issue_id"],
            "topic": issue["topic"],
            "severity": issue["severity"],
            "rationale": issue.get("rationale", ""),
        }
        for issue in frozen["issues"]
    ]
    mapping = slot_mapping(paper["paper_id"], method)
    reviews = {
        slot: clipped(load_review(run_dir, paper["paper_id"], method, arm), max_review_chars)
        for slot, arm in mapping.items()
    }
    user = (
        prompts.render("pooled_judge.score_user", title=paper["title"], issues=json.dumps(issues, ensure_ascii=False), review_s1=reviews["S1"], review_s2=reviews["S2"])
    )
    raw = judge.complete(system=prompts.render("pooled_judge.score_system"), user=user, call_label=f"cross_method_score_{method}")
    scores = extract_json_object(raw)
    validate_scores(scores, [issue["issue_id"] for issue in issues])
    write_json(
        target,
        {
            "paper_id": paper["paper_id"],
            "method": method,
            "prompt_sha256": prompts.fingerprint("pooled_judge"),
            "blinded_slot_mapping": mapping,
            "judge_model": judge.model,
            "scores": scores["issues"],
        },
    )
    return target


def score_rates(rows: list[dict[str, Any]], slot: str) -> dict[str, float]:
    statuses = [row[slot.lower()]["status"] for row in rows]
    return {
        "strict": sum(status == "Caught" for status in statuses) / len(statuses),
        "hit": sum(status != "Missed" for status in statuses) / len(statuses),
        "weighted": statistics.fmean(STATUS_WEIGHT[status] for status in statuses),
    }


def generation_usage(run_dir: Path, paper_id: str, method: str, arm: str) -> dict[str, float]:
    usage = read_json(run_path(run_dir, paper_id, method, arm)).get("usage", {})
    return {
        "total_tokens": float(usage.get("total_tokens", 0) or 0),
        "elapsed_seconds": float(usage.get("elapsed_seconds", usage.get("elapsed_s", 0)) or 0),
    }


def analyze(manifest: dict[str, Any], run_dir: Path, bootstrap_iterations: int) -> dict[str, Any]:
    paper_rows: list[dict[str, Any]] = []
    for paper in manifest["papers"]:
        for method in METHODS:
            judgement = read_json(run_dir / "judgements" / paper["paper_id"] / f"{method}.json")
            mapping = judgement["blinded_slot_mapping"]
            arm_to_slot = {arm: slot for slot, arm in mapping.items()}
            rates = {
                arm: score_rates(judgement["scores"], arm_to_slot[arm])
                for arm in ARMS
            }
            paper_rows.append(
                {
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "stratum": paper["stratum"],
                    "method": method,
                    "n_issues": len(judgement["scores"]),
                    "base": rates["base"],
                    "prior": rates["prior"],
                    "delta": {
                        metric: rates["prior"][metric] - rates["base"][metric]
                        for metric in rates["base"]
                    },
                    "usage": {
                        arm: generation_usage(run_dir, paper["paper_id"], method, arm)
                        for arm in ARMS
                    },
                }
            )

    summaries: dict[str, Any] = {}
    for method in METHODS:
        group = [row for row in paper_rows if row["method"] == method]
        metrics: dict[str, Any] = {}
        for metric in ("strict", "hit", "weighted"):
            deltas = [row["delta"][metric] for row in group]
            metrics[metric] = {
                "base_macro": statistics.fmean(row["base"][metric] for row in group),
                "prior_macro": statistics.fmean(row["prior"][metric] for row in group),
                "mean_paired_delta": statistics.fmean(deltas),
                "median_paired_delta": statistics.median(deltas),
                "bootstrap_95_ci": bootstrap_ci(
                    deltas,
                    bootstrap_iterations,
                    int(hashlib.sha256(f"{method}:{metric}".encode()).hexdigest()[:8], 16),
                ),
                "paired_test": paired_test(deltas),
            }
        summaries[method] = {"n_papers": len(group), "metrics": metrics}

    result = {
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "methods": summaries,
        "paper_level": paper_rows,
    }
    write_json(run_dir / "analysis.json", result)
    with (run_dir / "paper_level_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["paper_id", "stratum", "method", "metric", "base", "prior", "delta"])
        for row in paper_rows:
            for metric in ("strict", "hit", "weighted"):
                writer.writerow(
                    [
                        row["paper_id"],
                        row["stratum"],
                        row["method"],
                        metric,
                        row["base"][metric],
                        row["prior"][metric],
                        row["delta"][metric],
                    ]
                )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen unions and blindly score method arms.")
    add_prompt_argument(parser)
    parser.add_argument("--manifest", type=Path, default=ARTIFACT_ROOT / "Datasets/baseline_inputs/pilot_manifest.json")
    parser.add_argument("--run-id", default="cross_method_v1")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--judge-model", default="gpt-5.5")
    parser.add_argument("--judge-max-tokens", type=int, default=32000)
    parser.add_argument("--max-review-chars", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prompts = load_prompts(args.prompts)

    manifest = read_json(args.manifest)
    manifest["papers"] = [resolve_paper_paths(paper) for paper in manifest["papers"]]
    run_dir = ARTIFACT_ROOT / "Results/generated/baselines" / args.run_id
    key = api_key(load_config(args.config))
    if not key:
        raise RuntimeError("Missing OpenAI API key.")

    def judge() -> LLMProvider:
        return LLMProvider(
            provider="openai",
            model=args.judge_model,
            api_key=key,
            temperature=1.0,
            max_tokens=args.judge_max_tokens,
        )

    def tracked_call(function, *call_args, **call_kwargs):
        set_usage_context(args.run_id, ARTIFACT_ROOT / "Results/generated/baselines")
        try:
            return function(*call_args, **call_kwargs)
        finally:
            clear_usage_context()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        union_futures = [
            pool.submit(
                tracked_call,
                make_union,
                paper,
                run_dir=run_dir,
                judge=judge(),
                max_review_chars=args.max_review_chars,
                force=args.force,
                prompts=prompts,
            )
            for paper in manifest["papers"]
        ]
        for future in as_completed(union_futures):
            future.result()

        scoring_futures = [
            pool.submit(
                tracked_call,
                score_method,
                paper,
                method,
                run_dir=run_dir,
                judge=judge(),
                max_review_chars=args.max_review_chars,
                force=args.force,
                prompts=prompts,
            )
            for paper in manifest["papers"]
            for method in METHODS
        ]
        for future in as_completed(scoring_futures):
            future.result()

    analyze(manifest, run_dir, args.bootstrap_iterations)
    print(run_dir / "analysis.json")


if __name__ == "__main__":
    main()
