"""Summarize 100-paper Neutral judgments on paired and original frozen unions.

Human-reference precision here means issue-level overlap with public human-review
concerns, not factual validity. The original union includes candidate concerns;
its coverage score is recall, and factual precision cannot be inferred from it.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import argparse
import json
import random
import statistics

ROOT = Path(__file__).resolve().parents[2]
HIT = {"Caught", "Partial"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rate(statuses: list[str], strict: bool = False) -> float:
    if not statuses:
        return float("nan")
    accepted = {"Caught"} if strict else HIT
    return sum(status in accepted for status in statuses) / len(statuses)


def quantile_ci(values: list[float], seed: int = 1148, draws: int = 10000) -> list[float]:
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(draws))
    return [samples[int(0.025 * (draws - 1))], samples[int(0.975 * (draws - 1))]]


def reference_bootstrap(papers: list[dict], method: str, draws: int = 5000) -> dict:
    """Paper-cluster bootstrap for human-reference overlap, not validity."""
    counts = []
    for paper in papers:
        rows = paper["issues"]
        counts.append((
            sum(row[method] in HIT and row["human"] in HIT for row in rows),
            sum(row[method] in HIT for row in rows),
            sum(row["human"] in HIT for row in rows),
        ))
    rng = random.Random(1148 + sum(ord(char) for char in method))
    sampled = {"precision": [], "recall": [], "f1": []}
    n = len(counts)
    for _ in range(draws):
        selected = [counts[rng.randrange(n)] for _ in range(n)]
        shared, candidate, human = (sum(item[index] for item in selected) for index in range(3))
        precision = shared / candidate if candidate else 0.0
        recall = shared / human if human else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        for key, value in (("precision", precision), ("recall", recall), ("f1", f1)):
            sampled[key].append(value)
    return {
        key: [sorted(values)[int(0.025 * (draws - 1))], sorted(values)[int(0.975 * (draws - 1))]]
        for key, values in sampled.items()
    }


def summarize(papers: list[dict], methods: list[str]) -> dict:
    all_rows = [row for paper in papers for row in paper["issues"]]
    human_target = [row for row in all_rows if row["human"] in HIT]
    result = {"n_papers": len(papers), "n_union_issues": len(all_rows), "n_human_review_issues": len(human_target), "methods": {}}
    for method in methods:
        method_hits = [row for row in all_rows if row[method] in HIT]
        intersection = [row for row in method_hits if row["human"] in HIT]
        precision = len(intersection) / len(method_hits) if method_hits else 0.0
        recall = len(intersection) / len(human_target) if human_target else 0.0
        result["methods"][method] = {
            "union_hit_recall": rate([row[method] for row in all_rows]),
            "union_strict_recall": rate([row[method] for row in all_rows], strict=True),
            "human_target_hit_recall": rate([row[method] for row in human_target]),
            "human_target_strict_recall": rate([row[method] for row in human_target], strict=True),
            "human_overlap_precision_proxy": precision,
            "human_overlap_recall": recall,
            "human_overlap_f1_proxy": (2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
            "human_overlap_paper_bootstrap_95_ci": reference_bootstrap(papers, method),
            "n_candidate_hit_union_issues": len(method_hits),
            "n_candidate_hit_human_issues": len(intersection),
            "paper_macro_union_hit_recall": statistics.fmean(rate([row[method] for row in p["issues"]]) for p in papers),
        }
    pairs = [("agip", "neutral"), ("neutral", "gpt"), ("agip", "gpt")]
    result["paired_differences"] = {}
    for a, b in pairs:
        if a not in methods or b not in methods:
            continue
        delta = [rate([row[a] for row in p["issues"]]) - rate([row[b] for row in p["issues"]]) for p in papers]
        strict_delta = [rate([row[a] for row in p["issues"]], strict=True)
                        - rate([row[b] for row in p["issues"]], strict=True) for p in papers]
        human_delta = [
            rate([row[a] for row in p["issues"] if row["human"] in HIT])
            - rate([row[b] for row in p["issues"] if row["human"] in HIT])
            for p in papers if any(row["human"] in HIT for row in p["issues"])
        ]
        result["paired_differences"][f"{a}_minus_{b}"] = {
            "union_hit_macro_delta": statistics.fmean(delta),
            "union_hit_paper_bootstrap_95_ci": quantile_ci(delta),
            "union_hit_wins_losses_ties": [sum(v > 0 for v in delta), sum(v < 0 for v in delta), sum(v == 0 for v in delta)],
            "union_strict_macro_delta": statistics.fmean(strict_delta),
            "union_strict_paper_bootstrap_95_ci": quantile_ci(strict_delta, seed=1150),
            "union_strict_wins_losses_ties": [sum(v > 0 for v in strict_delta), sum(v < 0 for v in strict_delta), sum(v == 0 for v in strict_delta)],
            "human_target_hit_macro_delta": statistics.fmean(human_delta),
            "human_target_hit_paper_bootstrap_95_ci": quantile_ci(human_delta, seed=1149),
        }
    return result


def original_union_papers(records: list[dict], run_dir: Path) -> list[dict]:
    papers = []
    for record in records:
        matrix = read_json(Path(record["baseline_matrix_path"]))
        judged = read_json(run_dir / "frozen_union_judgements" / f"{record['paper_hash']}.json")
        if len(matrix["issues"]) != len(judged["scores"]):
            raise ValueError(f"Issue count mismatch: {record['paper_hash']}")
        issues = [
            {"human": issue["human_review"]["status"], "agip": issue["e3"]["status"],
             "gpt": issue["gpt"]["status"], "claude": issue["claude"]["status"],
             "neutral": score["status"]}
            for issue, score in zip(matrix["issues"], judged["scores"])
        ]
        papers.append({"paper_hash": record["paper_hash"], "stratum": record["stratum"], "issues": issues})
    return papers


def paired_union_papers(records: list[dict], run_dir: Path) -> list[dict]:
    papers = []
    for record in records:
        slug = Path(record["outputs"]["correct"]).parent.name
        judged = read_json(run_dir / "judgements" / slug / "correct_vs_neutral.json")
        reverse = {condition: slot.lower() for slot, condition in judged["meta"]["blinded_slot_mapping"].items()}
        issues = [
            {"human": issue[reverse["human_review"]]["status"],
             "agip": issue[reverse["correct"]]["status"],
             "neutral": issue[reverse["neutral"]]["status"],
             "gpt": issue[reverse["gpt_anchor"]]["status"]}
            for issue in judged["matrix"]["issues"]
        ]
        papers.append({"paper_hash": record["paper_hash"], "stratum": record["stratum"], "issues": issues})
    return papers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ARTIFACT_ROOT / "Results/frozen/legacy/persona_ablation/common100_neutral_v1")
    parser.add_argument("--output", type=Path, default=ARTIFACT_ROOT / "Results/generated/overlap_metrics.json")
    args = parser.parse_args()
    records = read_json(args.run_dir / "manifest.json")["papers"]
    if len(records) != 100 or len({r["paper_hash"] for r in records}) != 100:
        raise ValueError("Expected exactly 100 distinct paper records")
    report = {
        "interpretation": "Human-overlap precision/F1 are reference-overlap proxies, not factual validity precision. Original full union contains AGIP/GPT/Claude self-contributed issues; paired union contains AGIP/Neutral/GPT contributions.",
        "original_frozen_union": summarize(original_union_papers(records, args.run_dir), ["agip", "neutral", "gpt", "claude"]),
        "paired_neutral_union": summarize(paired_union_papers(records, args.run_dir), ["agip", "neutral", "gpt"]),
    }
    target = args.output.resolve()
    frozen = (ARTIFACT_ROOT / "Results/frozen").resolve()
    if target == frozen or frozen in target.parents:
        parser.error("Output must be outside Results/frozen")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
