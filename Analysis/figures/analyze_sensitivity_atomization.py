#!/usr/bin/env python3
"""Token-free sensitivity and atomization diagnostics from frozen artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import json
import math
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MATRIX_ROOT = ARTIFACT_ROOT / "Results/frozen/legacy/issue_matrix_pipeline_test"
OUT = ARTIFACT_ROOT / "Results/generated/sensitivity_atomization.json"

SOURCES = {
    "AGIP": ("e3", "*_openai_gpt-5.4_enhanced_two_pass.json"),
    "GPT": ("gpt", "*_openai_gpt-5.4_vanilla.json"),
    "Claude": ("claude", "*_anthropic_claude-opus-4-6_vanilla.json"),
}


def words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def pointers(text: str) -> int:
    match = re.search(r"(?im)^#{1,4}\s*POINTERS\s*$", text)
    if not match:
        return 0
    block = text[match.end() :]
    next_heading = re.search(r"(?m)^#{1,4}\s+", block)
    if next_heading:
        block = block[: next_heading.start()]
    return sum(
        bool(re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", line))
        for line in block.splitlines()
    )


def critique_text(payload: dict, source: str) -> str:
    if source == "AGIP":
        return payload["pass2_review"]["text"]
    provider = "openai" if source == "GPT" else "anthropic"
    return payload["critique"]["critiques"][provider]["text"]


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "median": percentile(values, 50),
        "q1": percentile(values, 25),
        "q3": percentile(values, 75),
    }


def spearman(values_a: list[float], values_b: list[float]) -> float:
    def ranks(values: list[float]) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        order = np.argsort(array, kind="mergesort")
        ranked = np.empty(len(array), dtype=float)
        start = 0
        while start < len(array):
            end = start + 1
            while end < len(array) and array[order[end]] == array[order[start]]:
                end += 1
            ranked[order[start:end]] = (start + end - 1) / 2 + 1
            start = end
        return ranked

    return float(np.corrcoef(ranks(values_a), ranks(values_b))[0, 1])


def main() -> None:
    matrices = sorted(MATRIX_ROOT.glob("*/*_issue_matrix.json"))
    if len(matrices) != 100:
        raise RuntimeError(f"Expected 100 matrices, found {len(matrices)}")

    counts = {name: {"Caught": 0, "Partial": 0, "Missed": 0} for name in [*SOURCES, "Human"]}
    rows = {name: [] for name in SOURCES}
    matrix_keys = {"AGIP": "e3", "GPT": "gpt", "Claude": "claude", "Human": "human_review"}

    for matrix_path in matrices:
        matrix = json.loads(matrix_path.read_text())
        issues = matrix["issues"]
        paper_dir = matrix_path.parent

        for source, key in matrix_keys.items():
            for issue in issues:
                status = issue[key]["status"].title()
                counts[source][status] += 1

        for source, (key, pattern) in SOURCES.items():
            files = list(paper_dir.glob(pattern))
            if len(files) != 1:
                raise RuntimeError(f"Expected one {source} artifact in {paper_dir}, found {len(files)}")
            text = critique_text(json.loads(files[0].read_text()), source)
            hit = sum(issue[key]["status"].lower() != "missed" for issue in issues) / len(issues)
            strict = sum(issue[key]["status"].lower() == "caught" for issue in issues) / len(issues)
            rows[source].append(
                {
                    "paper": matrix_path.stem.replace("_issue_matrix", ""),
                    "words": words(text),
                    "pointers": pointers(text),
                    "hit": hit,
                    "strict": strict,
                }
            )

    alphas = [0.0, 0.25, 1 / 3, 0.5, 2 / 3, 1.0]
    sensitivity = {}
    for source, source_counts in counts.items():
        total = sum(source_counts.values())
        strict = source_counts["Caught"] / total
        hit = (source_counts["Caught"] + source_counts["Partial"]) / total
        sensitivity[source] = {
            "counts": source_counts,
            "strict": strict,
            "hit": hit,
            "weighted": {f"{alpha:.4f}": strict + alpha * (hit - strict) for alpha in alphas},
        }

    atomization = {}
    for source, source_rows in rows.items():
        word_values = [row["words"] for row in source_rows]
        pointer_values = [row["pointers"] for row in source_rows]
        hit_values = [row["hit"] for row in source_rows]
        strict_values = [row["strict"] for row in source_rows]
        rho_hit = spearman(word_values, hit_values)
        rho_strict = spearman(word_values, strict_values)
        atomization[source] = {
            "n": len(source_rows),
            "words": summarize(word_values),
            "pointers": summarize(pointer_values),
            "missing_pointer_sections": sum(value == 0 for value in pointer_values),
            "spearman_words_hit": {"rho": rho_hit},
            "spearman_words_strict": {"rho": rho_strict},
            "spearman_pointers_hit": {"rho": spearman(pointer_values, hit_values)},
            "spearman_pointers_strict": {"rho": spearman(pointer_values, strict_values)},
        }

    result = {
        "matrix_count": len(matrices),
        "inventory_rows": sum(counts["AGIP"].values()),
        "sensitivity": sensitivity,
        "atomization": atomization,
        "definition": "C_alpha = R_strict + alpha (R_hit - R_strict)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
