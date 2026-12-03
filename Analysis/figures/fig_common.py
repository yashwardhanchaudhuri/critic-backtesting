"""Shared data loaders and styling for critique figure scripts."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import json
import statistics
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ARTIFACT_ROOT / "Paper"
FIGURES_DIR = ARTIFACT_ROOT / "Results/generated/figures"

E3_FREE_JSON = ARTIFACT_ROOT / "Results/frozen/baselines/e3_free_inventory_30_v1/provisional_analysis.json"
COMMON30_JSON = ARTIFACT_ROOT / "Results/frozen/baselines/common_30_base_analysis_v1/provisional_analysis.json"
PERSONA_JSON = ARTIFACT_ROOT / "Results/frozen/legacy/persona_ablation/common30_v1/analysis.json"
SCALE_JSON = ARTIFACT_ROOT / "Results/frozen/legacy/issue_matrix_technical_report/summary_metrics.json"
MATRIX_ROOT = ARTIFACT_ROOT / "Results/frozen/legacy/issue_matrix_pipeline_test"
MANIFEST_JSON = ARTIFACT_ROOT / "Results/frozen/baselines/common_30_paper_hashes.json"

# Soft "ice-cream" palette: muted/faded tones, CVD-safe via pervasive direct
# labels + legends (see validate_palette.js). Human is a neutral slate so the
# categorical set avoids an unsafe green<->rose pairing.
BLUE = "#6E97CE"       # AGIP (hero) — soft blueberry
BLUE_DARK = "#4E7BB5"  # deeper accent for emphasis marks
ORANGE = "#E7A63C"     # GPT — soft honey
GRAY = "#B4BCC7"
GRAY_DARK = "#6B7480"
GRID = "#E3E7EC"
GREEN = "#97A3B0"      # Human — soft slate (neutral baseline)
CLAUDE = "#CE7092"     # Claude — soft raspberry
CAUGHT = "#A9D2B4"     # soft mint
PARTIAL = "#F1D79E"    # soft vanilla
MISSED = "#E8ABA9"     # soft coral

DECISION_COLORS = {
    "oral": "#9DB8DD",
    "accepted": "#9BC7A8",
    "conditional": "#E7C79B",
    "rejected": "#DCA9AD",
}
DECISION_FILLS = {
    "oral": "#F7FBFE",
    "accepted": "#F5FAF7",
    "conditional": "#FFFAF6",
    "rejected": "#FDF6F6",
}

DECISION_ORDER = ["oral", "accepted", "conditional", "rejected"]
DECISION_LABELS = {
    "oral": "Oral",
    "accepted": "Accept",
    "conditional": "Cond.",
    "rejected": "Reject",
}
SEVERITY_ORDER = ["core", "important", "secondary"]
SCALE_METHODS = ["Human review", "E3", "GPT", "Claude"]
SCALE_LABELS = {
    "Human review": "Human",
    "E3": "AGIP",
    "GPT": "GPT",
    "Claude": "Claude",
}
SCALE_COLORS = {
    "Human": GREEN,
    "AGIP": BLUE,
    "E3": BLUE,
    "GPT": ORANGE,
    "Claude": CLAUDE,
}

COMMON30_SYSTEMS = [
    ("Reviewer2", "reviewer2"),
    ("MARG-S", "marg"),
    ("TreeReview", "treereview"),
    ("Human", "Human"),
    ("DeepReview", "deepreview"),
    ("Claude", "Claude"),
    ("GPT", "GPT"),
    ("AGIP", "E3"),
]

# Column order for the 8-way best-rigour-by-taxonomy heatmap: strongest
# best-rigour share first (see Results/frozen/baselines/best_rigour_8_common30_v1/summary.json).
BEST_RIGOUR_8_ORDER = [
    "AGIP", "GPT", "Claude", "MARG-S", "Human", "TreeReview", "Reviewer2", "DeepReview",
]

# Column order for the 10-way best-rigour-by-taxonomy heatmap: adds the two
# native-backbone systems (own fine-tuned/virgin weights, not the gpt-5.4
# adaptation) alongside the original 8, ordered by total best-rigour wins (see
# Results/frozen/baselines/best_rigour_10_common30_v1/summary.json).
BEST_RIGOUR_10_ORDER = [
    "AGIP", "GPT", "Claude", "MARG-S", "Human", "TreeReview", "Reviewer2",
    "DeepReview", "DeepReview-native", "Reviewer2-native",
]

PERSONA_CONTROLS = ["neutral", "checklist", "generic", "shuffled"]
PERSONA_LABELS = {
    "neutral": "Neutral",
    "checklist": "Checklist",
    "generic": "Generic",
    "shuffled": "Shuffled",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "pdf.fonttype": 42,
        }
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def method_slug(method: str) -> str:
    return {"Human review": "human", "E3": "e3", "GPT": "gpt", "Claude": "claude"}[method]


def percent(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else 100.0 * numerator / denominator


def pct(summary: dict[str, Any], method: str, metric: str) -> float:
    return 100.0 * summary[method]["metrics"][metric]["macro"]


def load_e3_free() -> dict[str, Any]:
    return read_json(E3_FREE_JSON)


def load_scale_metrics() -> dict[str, Any]:
    return read_json(SCALE_JSON)


def load_persona_ablation() -> dict[str, Any]:
    return read_json(PERSONA_JSON)


def _treereview_economics() -> dict[str, float | int]:
    manifest = read_json(MANIFEST_JSON)
    common = read_json(COMMON30_JSON)
    cohort_by_id = {row["paper_id"]: row["cohort"] for row in common["paper_level"]}
    tokens: list[float] = []
    seconds: list[float] = []
    for paper in manifest["papers"]:
        pid = paper["paper_id"]
        cohort = cohort_by_id.get(pid, "original_20")
        gen_root = (
            ARTIFACT_ROOT / "Results/frozen/baselines/common_backbone_20_v1/generations"
            if cohort == "original_20"
            else ARTIFACT_ROOT / "Results/frozen/baselines/common_backbone_additional_10_v1/generations"
        )
        payload = read_json(gen_root / pid / "treereview" / "base.json")
        usage = payload.get("usage", {})
        tokens.append(float(usage.get("total_tokens", 0) or 0))
        if usage.get("elapsed_seconds") is not None:
            seconds.append(float(usage["elapsed_seconds"]))
    return {
        "avg_tokens": round(statistics.fmean(tokens)) if tokens else 0,
        "avg_seconds": round(statistics.fmean(seconds), 1) if seconds else 0,
        "n": len(tokens),
    }


def load_panel_inputs() -> dict[str, Any]:
    """Load recall percentages and token/latency summaries for rendering."""
    return read_json(ARTIFACT_ROOT / "Results/frozen/plot_inputs/common30_panels.json")


def load_common30_economics() -> dict[str, dict[str, float | int | None]]:
    """Return per-system token/latency for the common-30 frontier plot."""
    common = read_json(COMMON30_JSON)
    econ = common["economics"]
    treereview = _treereview_economics()
    panels = load_panel_inputs()
    return {
        "E3": {
            "tokens": econ["E3"]["avg_visible_token_lower_bound"],
            "seconds": econ["E3"]["avg_seconds"],
        },
        "GPT": panels["economics"]["GPT"],
        "Claude": panels["economics"]["Claude"],
        "DeepReview": {
            "tokens": econ["DeepReview"]["avg_tokens"],
            "seconds": econ["DeepReview"]["avg_seconds"],
        },
        "Reviewer2": {
            "tokens": econ["Reviewer2"]["avg_tokens"],
            "seconds": econ["Reviewer2"]["avg_seconds"],
        },
        "MARG-S": {
            "tokens": econ["MARG"]["avg_tokens"],
            "seconds": econ["MARG"]["avg_seconds"],
        },
        "TreeReview": {
            "tokens": treereview["avg_tokens"],
            "seconds": treereview["avg_seconds"],
        },
    }


def load_matrices() -> tuple[Any, Any, Any]:
    """Load the archived metric tables for rendering, without rebuilding reports."""
    import pandas as pd

    report = ARTIFACT_ROOT / "Results/frozen/legacy/issue_matrix_technical_report"
    paper_df = pd.read_csv(report / "paper_level_raw.csv", keep_default_na=False)
    issue_df = pd.read_csv(report / "issue_level_metrics.csv", keep_default_na=False)
    paper_metrics = pd.read_csv(report / "paper_level_metrics.csv", keep_default_na=False)
    if len(paper_df) != 100 or len(issue_df) != 4598 or len(paper_metrics) != 100:
        raise ValueError("Plotting requires the archived 100-paper/4,598-concern metric tables")
    return paper_df, issue_df, paper_metrics


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {path}")
