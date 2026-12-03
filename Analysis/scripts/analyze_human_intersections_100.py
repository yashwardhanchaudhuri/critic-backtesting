"""Count human-reviewed concern intersections on the paired 100-paper matrix.

These are overlaps of judge-merged concern rows, not factual precision of
generated critique pointers. All human-coverage rates use the same target.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import argparse
import json


HIT = {"Caught", "Partial"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ARTIFACT_ROOT
        / "Results/frozen/legacy/persona_ablation/common100_neutral_v1",
    )
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    papers = manifest["papers"]
    if len(papers) != 100 or len({paper["paper_hash"] for paper in papers}) != 100:
        raise ValueError("Expected 100 distinct papers")

    rows: list[dict[str, bool]] = []
    for paper in papers:
        slug = Path(paper["outputs"]["correct"]).parent.name
        judged = json.loads(
            (args.run_dir / "judgements" / slug / "correct_vs_neutral.json").read_text(
                encoding="utf-8"
            )
        )
        slots = {
            condition: slot.lower()
            for slot, condition in judged["meta"]["blinded_slot_mapping"].items()
        }
        for issue in judged["matrix"]["issues"]:
            rows.append(
                {
                    "human": issue[slots["human_review"]]["status"] in HIT,
                    "agip": issue[slots["correct"]]["status"] in HIT,
                    "neutral": issue[slots["neutral"]]["status"] in HIT,
                    "gpt": issue[slots["gpt_anchor"]]["status"] in HIT,
                }
            )

    human = [row for row in rows if row["human"]]
    methods = ("agip", "neutral", "gpt")
    result = {
        "n_papers": len(papers),
        "n_union_concerns": len(rows),
        "n_human_review_concerns": len(human),
        "method_human_hits": {
            method: sum(row[method] for row in human) for method in methods
        },
        "agip_pair_intersections": {},
    }
    for comparator in ("neutral", "gpt"):
        shared = [row for row in rows if row["agip"] and row[comparator]]
        result["agip_pair_intersections"][comparator] = {
            "shared_pooled_concerns": len(shared),
            "shared_human_review_concerns": sum(row["human"] for row in shared),
            "agip_only_human_review_concerns": sum(
                row["agip"] and not row[comparator] for row in human
            ),
            "comparator_only_human_review_concerns": sum(
                not row["agip"] and row[comparator] for row in human
            ),
            "neither_human_review_concerns": sum(
                not row["agip"] and not row[comparator] for row in human
            ),
        }
        partition = result["agip_pair_intersections"][comparator]
        if (
            partition["shared_human_review_concerns"]
            + partition["agip_only_human_review_concerns"]
            + partition["comparator_only_human_review_concerns"]
            + partition["neither_human_review_concerns"]
            != len(human)
        ):
            raise ValueError(f"Human-review partition failed for {comparator}")
    all_shared = [row for row in rows if all(row[method] for method in methods)]
    result["all_three_intersection"] = {
        "shared_pooled_concerns": len(all_shared),
        "shared_human_review_concerns": sum(row["human"] for row in all_shared),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
