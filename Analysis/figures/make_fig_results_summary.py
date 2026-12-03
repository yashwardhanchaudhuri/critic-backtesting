#!/usr/bin/env python3
"""Generate the compact main-paper results and analysis summary figures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fig_common import (
    BLUE,
    CLAUDE,
    COMMON30_SYSTEMS,
    FIGURES_DIR,
    GRAY,
    GRAY_DARK,
    GREEN,
    GRID,
    ORANGE,
    PERSONA_CONTROLS,
    PERSONA_LABELS,
    SCALE_COLORS,
    load_common30_economics,
    load_panel_inputs,
    load_e3_free,
    load_persona_ablation,
    load_scale_metrics,
    pct,
    save_fig,
    setup_style,
)

OUT = FIGURES_DIR / "fig01_results_summary.pdf"
ANALYSIS_OUT = FIGURES_DIR / "fig02_analysis_summary.pdf"
LOO8_RESULTS = ARTIFACT_ROOT / "Results/frozen/baselines/leave_one_source_out_8_common30_v1/analysis.json"


def make_results_summary() -> None:
    e3_free = load_e3_free()
    summary = e3_free["summary"]
    heldout = json.loads(LOO8_RESULTS.read_text(encoding="utf-8"))["summary"]
    economics = load_common30_economics()
    persona = load_persona_ablation()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.1, 1.90),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0], "wspace": 0.43},
    )

    # (a) Recall on the human-salient pooled slice.
    ax = axes[0]
    labels = ["AGIP", "MARG-S", "GPT", "Claude", "TreeReview", "DeepReview", "Reviewer2"]
    recall = load_panel_inputs()["human_salient_hit_recall"]
    hit = np.array([recall[label] for label in labels])
    order = np.argsort(hit)
    labels = [labels[i] for i in order]
    hit = hit[order]
    colors = [BLUE if label == "AGIP" else GRAY for label in labels]
    y = np.arange(len(labels))
    ax.barh(y, hit, color=colors, height=0.66)
    ax.set_yticks(y, labels)
    ax.set_xlim(45, 94)
    ax.set_xlabel("Human-salient hit recall (%)")
    ax.set_title("(a) Human-salient recall", weight="bold", loc="left", pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for yi, value in zip(y, hit):
        ax.text(value + 0.8, yi, f"{value:.1f}", va="center", fontsize=5.8)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    # (b) Human-salient recall versus generation cost.
    ax = axes[1]
    frontier = [
        ("GPT (base)", economics["GPT"]["tokens"], recall["GPT"], ORANGE, "o"),
        ("Claude (base)", economics["Claude"]["tokens"], recall["Claude"], CLAUDE, "o"),
        ("DeepReview", economics["DeepReview"]["tokens"], recall["DeepReview"], GRAY_DARK, "o"),
        ("TreeReview", economics["TreeReview"]["tokens"], recall["TreeReview"], GRAY_DARK, "o"),
        ("AGIP", economics["E3"]["tokens"], recall["AGIP"], BLUE, "*"),
        ("Reviewer2", economics["Reviewer2"]["tokens"], recall["Reviewer2"], GRAY_DARK, "o"),
        ("MARG-S", economics["MARG-S"]["tokens"], recall["MARG-S"], GRAY_DARK, "o"),
    ]
    offsets = {
        "AGIP": (5, 3),
        "GPT (base)": (4, 4),
        "Claude (base)": (4, -9),
        "DeepReview": (4, -9),
        "Reviewer2": (3, -9),
        "MARG-S": (-30, 4),
        "TreeReview": (3, -10),
    }
    for label, tokens, recall, color, marker in frontier:
        ax.scatter(
            tokens,
            recall,
            s=68 if marker == "*" else 28,
            color=color,
            marker=marker,
            zorder=3,
        )
        ax.annotate(
            label, (tokens, recall), xytext=offsets[label],
            textcoords="offset points", fontsize=5.8, color=color,
            weight="bold" if label == "AGIP" else "regular",
        )
    ax.set_xscale("log")
    ax.set_xlim(17_000, 6_000_000)
    ax.set_ylim(50, 91)
    ax.set_xlabel("Recorded tokens / paper (log)")
    ax.set_ylabel("Human-salient hit recall (%)")
    ax.set_title("(b) Recall-compute frontier", weight="bold", loc="left", pad=6)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # (c) Paired gains from the paper-specific plan over each control.
    ax = axes[2]
    controls = [PERSONA_LABELS[c] for c in PERSONA_CONTROLS]
    x = np.arange(len(controls))
    strict = np.array([
        100 * persona["comparisons"][c]["metrics"]["strict"]["mean_paired_delta"]
        for c in PERSONA_CONTROLS
    ])
    hit = np.array([
        100 * persona["comparisons"][c]["metrics"]["hit"]["mean_paired_delta"]
        for c in PERSONA_CONTROLS
    ])
    width = 0.34
    bars_strict = ax.bar(x - width / 2, strict, width, color=BLUE, label="Strict")
    bars_hit = ax.bar(x + width / 2, hit, width, color=ORANGE, label="Hit")
    ax.axhline(0, color=GRAY_DARK, linewidth=0.6)
    ax.set_xticks(x, controls, rotation=23, ha="right")
    ax.set_ylim(0, 13.2)
    ax.set_ylabel("Aligned-plan gain (pp)")
    ax.set_title("(c) Inspection-plan gains", weight="bold", loc="left", pad=6)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="upper left",
              columnspacing=0.9, handletextpad=0.35)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for bars in (bars_strict, bars_hit):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.25,
                f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=5.2,
            )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.subplots_adjust(left=0.105, right=0.970, top=0.80, bottom=0.27)
    # Preserve the 1.90-inch canvas so this row matches the compact height of
    # the three standalone panels below; tight cropping changes that ratio.
    fig.savefig(OUT)
    plt.close(fig)


def make_analysis_summary() -> None:
    metrics = load_scale_metrics()
    severity_hit = metrics["method_severity_hit"]
    severity_size = metrics["severity_size"]
    human_salient = metrics["method_human_salient_hit"]
    human_missed = metrics["method_human_missed_hit_count"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.1, 2.05),
        gridspec_kw={"width_ratios": [1.45, 0.8, 0.8], "wspace": 0.42},
    )

    # (a) Severity-stratified hit recall (100-paper, four sources).
    ax = axes[0]
    severities = [
        f"Core\n($n$={severity_size['core']:,})",
        f"Important\n($n$={severity_size['important']:,})",
        f"Secondary\n($n$={severity_size['secondary']:,})",
    ]
    method_keys = ["Human review", "E3", "GPT", "Claude"]
    x = np.arange(len(severities))
    width = 0.19
    label_map = {"Human review": "Human", "E3": "AGIP", "GPT": "GPT", "Claude": "Claude"}
    for j, method in enumerate(method_keys):
        label = label_map[method]
        vals = [severity_hit[method][sev] for sev in ["core", "important", "secondary"]]
        ax.bar(x + (j - 1.5) * width, vals, width, label=label, color=SCALE_COLORS[label])
    ax.set_xticks(x, severities)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Hit recall (%)")
    ax.set_title("(a) Coverage by consequence", weight="bold", pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    # Upper-right over the Secondary cluster (bars stay below ~62%).
    ax.legend(
        frameon=False,
        fontsize=5.2,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.84, 0.84),
        bbox_transform=ax.transAxes,
        borderaxespad=0.0,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # (b) Recall on the human-salient slice.
    ax = axes[1]
    names = ["AGIP", "GPT", "Claude"]
    vals = [human_salient[m] for m in ["E3", "GPT", "Claude"]]
    bars = ax.bar(names, vals, color=[BLUE, ORANGE, CLAUDE], width=0.66)
    ax.set_ylim(60, 96)
    ax.set_ylabel("Hit recall (%)")
    ax.set_title("(b) Human-salient recall", weight="bold", pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.1f}", ha="center", fontsize=5.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # (c) Concerns recovered beyond human reviews.
    ax = axes[2]
    vals = [human_missed[m] for m in ["E3", "GPT", "Claude"]]
    bars = ax.bar(names, vals, color=[BLUE, ORANGE, CLAUDE], width=0.66)
    ax.set_ylim(0, 1800)
    ax.set_ylabel("Human-missed concerns")
    ax.set_title("(c) Value beyond humans", weight="bold", pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 35, f"{value:,}", ha="center", fontsize=5.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.26)
    save_fig(fig, ANALYSIS_OUT)


def main() -> None:
    setup_style()
    make_results_summary()
    make_analysis_summary()


if __name__ == "__main__":
    main()
