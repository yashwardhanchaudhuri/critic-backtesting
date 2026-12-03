"""Blindly judge and analyze pairwise persona ablations.

Each comparator is evaluated against the correct E3 persona on a union generated
from four blinded streams: human reviews, correct E3, the comparator, and the
existing prompt-matched GPT critique. Correct/comparator slot order is
deterministically counterbalanced per paper to limit position bias.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT
from core.prompts import PromptCatalog, load_prompts, add_prompt_argument, check_cached_prompts

import argparse
import csv
import hashlib
import importlib
import json
import logging
import math
import os
import random
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for path in (ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from core.llm_provider import LLMProvider, clear_usage_context, set_usage_context  # noqa: E402
from issue_matrix_pipeline import (  # noqa: E402
    build_judge_prompt,
    critique_text,
    extract_json_object,
    load_human_bundle,
    validate_judge_matrix,
)

LOG = logging.getLogger(__name__)
COMPARATORS = ("neutral", "generic", "shuffled", "checklist")
STATUS_WEIGHT = {"Caught": 1.0, "Partial": 0.5, "Missed": 0.0}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def api_key(config: dict[str, Any], provider: str) -> str:
    env_name = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(provider, "")
    return os.environ.get(env_name, "") or config.get("api_keys", {}).get(provider, "")


def deterministic_slots(paper_hash: str, comparator: str) -> dict[str, str]:
    digest = hashlib.sha256(f"{paper_hash}:{comparator}".encode("utf-8")).digest()
    if digest[0] % 2 == 0:
        return {"M2": "correct", "M3": comparator}
    return {"M2": comparator, "M3": "correct"}


def load_anchor_gpt(record: dict[str, Any]) -> str:
    baseline_dir = Path(record["baseline_matrix_path"]).parent
    matches = sorted(baseline_dir.glob("*_openai_gpt-5.4_vanilla.json"))
    if not matches:
        raise FileNotFoundError(f"Missing GPT anchor in {baseline_dir}")
    return critique_text(load_json(matches[-1]), "gpt")


def run_comparison(
    record: dict[str, Any],
    comparator: str,
    *,
    output_dir: Path,
    run_id: str,
    config: dict[str, Any],
    judge_provider: str,
    judge_model: str,
    judge_max_tokens: int,
    max_source_chars: int,
    force: bool,
    prompts: PromptCatalog | None = None,
) -> Path:
    prompts = prompts or load_prompts()
    paper_slug = Path(record["Results/generated"]["correct"]).parent.name
    target = output_dir / run_id / "judgements" / paper_slug / f"correct_vs_{comparator}.json"
    if target.exists() and not force:
        check_cached_prompts(load_json(target), prompts.fingerprint("issue_judge"))
        LOG.info("Cached judgement %s | %s", record["title"], comparator)
        return target

    correct = load_json(Path(record["Results/generated"]["correct"]))["review"]
    ablated = load_json(Path(record["Results/generated"][comparator]))["review"]
    slots = deterministic_slots(record["paper_hash"], comparator)
    slot_text = {
        slot: correct if condition == "correct" else ablated
        for slot, condition in slots.items()
    }
    human_bundle = load_human_bundle(Path(record["paper_dir"]))
    anchor = load_anchor_gpt(record)

    prompt = build_judge_prompt(
        title=record["title"],
        human_bundle=human_bundle,
        e3_text=slot_text["M2"],
        gpt_text=slot_text["M3"],
        claude_text=anchor,
        max_source_chars=max_source_chars,
        prompts=prompts,
    )
    key = api_key(config, judge_provider)
    if not key:
        raise RuntimeError(f"Missing API key for judge provider {judge_provider}.")
    judge = LLMProvider(
        provider=judge_provider,
        model=judge_model,
        api_key=key,
        # GPT-5.5 only supports its default sampling temperature.
        temperature=1.0,
        max_tokens=judge_max_tokens,
    )
    raw = judge.complete(
        system=prompts.render("issue_judge.system"),
        user=prompt,
        call_label=f"persona_ablation_judge_{comparator}",
    )
    matrix = extract_json_object(raw)
    validate_judge_matrix(matrix)
    result = {
        "meta": {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "judge_provider": judge_provider,
            "judge_model": judge_model,
            "paper_hash": record["paper_hash"],
            "comparator": comparator,
            "prompt_sha256": prompts.fingerprint("issue_judge"),
            "blinded_slot_mapping": {
                "M1": "human_review",
                **slots,
                "M4": "gpt_anchor",
            },
        },
        "matrix": matrix,
    }
    write_json(target, result)
    LOG.info(
        "Saved judgement %s | %s | %d issues",
        record["title"],
        comparator,
        len(matrix["issues"]),
    )
    return target


def process_paper(
    record: dict[str, Any],
    *,
    output_dir: Path,
    run_id: str,
    config: dict[str, Any],
    judge_provider: str,
    judge_model: str,
    judge_max_tokens: int,
    max_source_chars: int,
    comparators: tuple[str, ...],
    force: bool,
    prompts: PromptCatalog | None = None,
) -> list[Path]:
    prompts = prompts or load_prompts()
    set_usage_context(run_id, output_dir)
    try:
        return [
            run_comparison(
                record,
                comparator,
                output_dir=output_dir,
                run_id=run_id,
                config=config,
                judge_provider=judge_provider,
                judge_model=judge_model,
                judge_max_tokens=judge_max_tokens,
                max_source_chars=max_source_chars,
                force=force,
                prompts=prompts,
            )
            for comparator in comparators
        ]
    finally:
        clear_usage_context()


def paper_metrics(judgement: dict[str, Any]) -> dict[str, Any]:
    mapping = judgement["meta"]["blinded_slot_mapping"]
    condition_to_slot = {condition: slot for slot, condition in mapping.items()}
    comparator = judgement["meta"]["comparator"]
    issues = judgement["matrix"]["issues"]

    def rates(condition: str) -> dict[str, float]:
        key = condition_to_slot[condition].lower()
        statuses = [issue[key]["status"] for issue in issues]
        count = len(statuses)
        return {
            "strict": sum(status == "Caught" for status in statuses) / count,
            "hit": sum(status != "Missed" for status in statuses) / count,
            "weighted": sum(STATUS_WEIGHT[status] for status in statuses) / count,
        }

    correct = rates("correct")
    ablated = rates(comparator)
    return {
        "comparator": comparator,
        "n_issues": len(issues),
        "correct": correct,
        "ablated": ablated,
        "delta": {metric: correct[metric] - ablated[metric] for metric in correct},
    }


def bootstrap_ci(values: list[float], iterations: int, seed: int) -> list[float]:
    if not values:
        return [math.nan, math.nan]
    rng = random.Random(seed)
    means = [
        statistics.fmean(rng.choice(values) for _ in values)
        for _ in range(iterations)
    ]
    means.sort()
    low = means[int(0.025 * (iterations - 1))]
    high = means[int(0.975 * (iterations - 1))]
    return [low, high]


def paired_test(values: list[float]) -> dict[str, Any]:
    nonzero = [value for value in values if abs(value) > 1e-12]
    result: dict[str, Any] = {
        "n": len(values),
        "positive": sum(value > 0 for value in values),
        "negative": sum(value < 0 for value in values),
        "ties": len(values) - len(nonzero),
    }
    if not nonzero:
        return {**result, "wilcoxon_statistic": 0.0, "wilcoxon_pvalue": 1.0}
    try:
        scipy_stats = importlib.import_module("scipy.stats")
        test = scipy_stats.wilcoxon(
            values,
            zero_method="wilcox",
            alternative="two-sided",
        )
        result.update(
            {
                "wilcoxon_statistic": float(test.statistic),
                "wilcoxon_pvalue": float(test.pvalue),
            }
        )
    except (ImportError, ValueError):
        result.update({"wilcoxon_statistic": None, "wilcoxon_pvalue": None})
    return result


def load_usage(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "elapsed_s": 0.0}
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "calls": len(records),
        "prompt_tokens": sum(record.get("prompt_tokens") or 0 for record in records),
        "completion_tokens": sum(record.get("completion_tokens") or 0 for record in records),
        "total_tokens": sum(record.get("total_tokens") or 0 for record in records),
        "elapsed_s": sum(record.get("elapsed_s") or 0.0 for record in records),
        "by_label": {
            label: {
                "calls": len(group),
                "prompt_tokens": sum(record.get("prompt_tokens") or 0 for record in group),
                "completion_tokens": sum(record.get("completion_tokens") or 0 for record in group),
                "elapsed_s": sum(record.get("elapsed_s") or 0.0 for record in group),
            }
            for label in sorted({record.get("label", "unlabelled") for record in records})
            for group in [[r for r in records if r.get("label", "unlabelled") == label]]
        },
    }


def analyze(
    manifest: dict[str, Any],
    judgement_paths: list[Path],
    *,
    output_dir: Path,
    run_id: str,
    bootstrap_iterations: int,
) -> dict[str, Any]:
    paper_lookup = {record["paper_hash"]: record for record in manifest["papers"]}
    rows: list[dict[str, Any]] = []
    for path in sorted(set(judgement_paths)):
        judgement = load_json(path)
        metrics = paper_metrics(judgement)
        record = paper_lookup[judgement["meta"]["paper_hash"]]
        rows.append(
            {
                "paper_hash": record["paper_hash"],
                "title": record["title"],
                "stratum": record["stratum"],
                **metrics,
                "judgement_path": str(path),
            }
        )

    comparisons: dict[str, Any] = {}
    for comparator in sorted({row["comparator"] for row in rows}):
        group = [row for row in rows if row["comparator"] == comparator]
        metric_summary: dict[str, Any] = {}
        for metric in ("strict", "hit", "weighted"):
            deltas = [row["delta"][metric] for row in group]
            metric_summary[metric] = {
                "correct_macro": statistics.fmean(row["correct"][metric] for row in group),
                "ablated_macro": statistics.fmean(row["ablated"][metric] for row in group),
                "mean_paired_delta": statistics.fmean(deltas),
                "median_paired_delta": statistics.median(deltas),
                "bootstrap_95_ci": bootstrap_ci(
                    deltas,
                    iterations=bootstrap_iterations,
                    seed=int(hashlib.sha256(f"{comparator}:{metric}".encode()).hexdigest()[:8], 16),
                ),
                "paired_test": paired_test(deltas),
                "delta_by_stratum": {
                    stratum: statistics.fmean(
                        row["delta"][metric] for row in group if row["stratum"] == stratum
                    )
                    for stratum in sorted({row["stratum"] for row in group})
                },
            }
        comparisons[comparator] = {
            "n_papers": len(group),
            "n_union_issues": sum(row["n_issues"] for row in group),
            "metrics": metric_summary,
        }

    run_dir = output_dir / run_id
    analysis = {
        "run_id": run_id,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "design": (
            "Pairwise blinded unions: human + correct persona + one comparator + "
            "prompt-matched GPT anchor; correct/comparator slots counterbalanced."
        ),
        "comparisons": comparisons,
        "usage": load_usage(run_dir / "llm_usage.jsonl"),
        "paper_level": rows,
    }
    write_json(run_dir / "analysis.json", analysis)

    csv_path = run_dir / "paper_level_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "paper_hash",
                "title",
                "stratum",
                "comparator",
                "n_issues",
                "metric",
                "correct",
                "ablated",
                "paired_delta",
            ]
        )
        for row in rows:
            for metric in ("strict", "hit", "weighted"):
                writer.writerow(
                    [
                        row["paper_hash"],
                        row["title"],
                        row["stratum"],
                        row["comparator"],
                        row["n_issues"],
                        metric,
                        row["correct"][metric],
                        row["ablated"][metric],
                        row["delta"][metric],
                    ]
                )
    return analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_prompt_argument(parser)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ARTIFACT_ROOT / "Results/generated" / "persona_ablation",
    )
    parser.add_argument("--run-id", default="stratified_pilot_v1")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--judge-provider", default="openai")
    parser.add_argument("--judge-model", default="gpt-5.5")
    parser.add_argument("--judge-max-tokens", type=int, default=32000)
    parser.add_argument("--max-source-chars", type=int, default=70000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--comparators",
        nargs="+",
        choices=COMPARATORS,
        default=list(COMPARATORS),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    run_dir = args.output_dir / args.run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Generation manifest not found: {manifest_path}. Finish generation first."
        )
    manifest = load_json(manifest_path)
    config = load_config(args.config)
    judgement_paths: list[Path] = []
    failures: list[str] = []

    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="judge") as pool:
        futures = {
            pool.submit(
                process_paper,
                record,
                output_dir=args.output_dir,
                run_id=args.run_id,
                config=config,
                judge_provider=args.judge_provider,
                judge_model=args.judge_model,
                judge_max_tokens=args.judge_max_tokens,
                max_source_chars=args.max_source_chars,
                comparators=tuple(args.comparators),
                force=args.force,
                prompts=prompts,
            ): record["title"]
            for record in manifest["papers"]
        }
        for future in as_completed(futures):
            title = futures[future]
            try:
                judgement_paths.extend(future.result())
            except Exception:
                failures.append(title)
                LOG.exception("Failed judging paper: %s", title)

    analysis = analyze(
        manifest,
        judgement_paths,
        output_dir=args.output_dir,
        run_id=args.run_id,
        bootstrap_iterations=args.bootstrap_iterations,
    )
    LOG.info(
        "Analyzed %d judgements across %d comparisons",
        len(judgement_paths),
        len(analysis["comparisons"]),
    )
    if failures:
        LOG.error("Failed papers: %s", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
