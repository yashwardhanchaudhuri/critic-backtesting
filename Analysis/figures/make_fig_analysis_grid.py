#!/usr/bin/env python3
"""Combined 2x2 analysis grid for the critique study (100-paper scale study).

Consolidates the most important scale-study panels into a single full-width
figure: (a) coverage profile, (b) hit recall by severity, (c) human-salient
recall, (d) best-rigour share by taxonomy. Uses the shared soft palette.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import json
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from fig_common import (
    load_panel_inputs,
    BLUE,
    CLAUDE,
    GRAY,
    ORANGE,
    CAUGHT,
    GRAY_DARK,
    GRID,
    MISSED,
    PARTIAL,
    ROOT,
    SCALE_COLORS,
    SCALE_LABELS,
    SCALE_METHODS,
    SEVERITY_ORDER,
    load_matrices,
    load_scale_metrics,
    save_fig,
    setup_style,
    FIGURES_DIR,
)

sys.path.insert(0, str(ROOT / "Method" / "AGIP"))
from fig_common import method_slug, percent  # noqa: E402

from make_fig_taxonomy8 import build_share_matrix, load_records  # noqa: E402

LOO8_RESULTS = ARTIFACT_ROOT / "Results/frozen/baselines/leave_one_source_out_8_common30_v1/analysis.json"


def _panel_coverage(ax, issue_df: pd.DataFrame) -> None:
    status_order = ["Caught", "Partial", "Missed"]
    status_colors = {"Caught": CAUGHT, "Partial": PARTIAL, "Missed": MISSED}
    rows = []
    for method in SCALE_METHODS:
        slug = method_slug(method)
        counts = issue_df[f"{slug}_status"].value_counts()
        n = len(issue_df)
        rows.append(
            {
                "method": SCALE_LABELS[method],
                "Caught": percent(counts.get("Caught", 0), n),
                "Partial": percent(counts.get("Partial", 0), n),
                "Missed": percent(counts.get("Missed", 0), n),
            }
        )
    df = pd.DataFrame(rows).set_index("method")
    left = np.zeros(len(df))
    for status in status_order:
        vals = df[status].values
        ax.barh(df.index, vals, left=left, color=status_colors[status],
                label=status, height=0.62, edgecolor="white", linewidth=0.8)
        left += vals
    ax.set_xlim(0, 112)
    ax.set_xlabel("Share of union issues (%)")
    ax.set_title("(a) Coverage profile at scale", weight="bold", pad=7)
    ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), handlelength=1.1, columnspacing=1.2)
    for idx, method in enumerate(df.index):
        hit = df.loc[method, "Caught"] + df.loc[method, "Partial"]
        ax.text(103, idx, f"{hit:.1f}%", va="center", ha="left", fontsize=7,
                color=SCALE_COLORS[method], weight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _panel_severity(ax, metrics: dict) -> None:
    severity_hit = metrics["method_severity_hit"]
    severity_size = metrics["severity_size"]
    sev_labels = [
        f"Core\n($n$={severity_size['core']:,})",
        f"Important\n($n$={severity_size['important']:,})",
        f"Secondary\n($n$={severity_size['secondary']:,})",
    ]
    x = np.arange(len(SEVERITY_ORDER))
    width = 0.19
    for j, method in enumerate(SCALE_METHODS):
        label = SCALE_LABELS[method]
        vals = [severity_hit[method][sev] for sev in SEVERITY_ORDER]
        ax.bar(x + (j - 1.5) * width, vals, width, label=label,
               color=SCALE_COLORS[label], edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, sev_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Hit recall (%)")
    ax.set_title("(b) Hit recall by severity", weight="bold", pad=7)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), handlelength=1.1, columnspacing=1.0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _panel_human_salient(ax, metrics: dict) -> None:
    """Common-30 recall restricted to concerns raised by ICLR reviewers."""
    names = ["AGIP", "MARG-S", "GPT", "Claude", "TreeReview", "DeepReview", "Reviewer2"]
    recall = load_panel_inputs()["human_salient_hit_recall"]
    vals = [recall[name] for name in names]
    colors = [BLUE] + [GRAY] * 6
    y = np.arange(len(names))
    bars = ax.barh(y, vals, color=colors, height=0.64,
                   edgecolor="white", linewidth=0.5)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(45, 94)
    ax.set_xlabel("Human-salient hit recall (%)")
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, vals):
        ax.text(value + 0.7, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}", va="center", fontsize=5.8,
                weight="bold" if value == vals[0] else "normal",
                color=GRAY_DARK)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


def _panel_heldout_overlap(ax) -> None:
    """Symmetric leave-one-source-out overlap on the common 30 papers."""
    summary = json.loads(LOO8_RESULTS.read_text(encoding="utf-8"))["summary"]
    names = list(summary)
    vals = np.array([100 * summary[name]["metrics"]["hit"]["macro"] for name in names])
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = vals[order]
    colors = [BLUE if name == "AGIP" else GRAY for name in names]
    y = np.arange(len(names))
    bars = ax.barh(y, vals, color=colors, height=0.64, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y, names)
    ax.set_xlim(40, 75)
    ax.set_xlabel("Recovered by other sources (%)")
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, vals):
        ax.text(value + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}", va="center", fontsize=5.8,
                weight="bold" if value == vals[-1] else "normal", color=GRAY_DARK)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


def _panel_taxonomy(ax, issue_df: pd.DataFrame) -> None:
    cat_order = (
        issue_df["category_short"].value_counts().index.tolist()[:8]
    )
    data = []
    for cat in cat_order:
        group = issue_df[issue_df["category_short"].eq(cat)]
        row = {"category": cat}
        for method in SCALE_METHODS:
            row[SCALE_LABELS[method]] = percent(
                group["best_rigour"].eq(method).sum(), len(group)
            )
        data.append(row)
    df = pd.DataFrame(data).set_index("category")
    cmap = LinearSegmentedColormap.from_list("critic_tax", ["#FBF7F0", "#CDDCF1", BLUE])
    sns.heatmap(df, cmap=cmap, annot=True, fmt=".0f", linewidths=1.0,
                linecolor="white", vmin=0, vmax=100,
                cbar_kws={"shrink": 0.7, "label": "Best-rigour (%)"},
                annot_kws={"fontsize": 6.5}, ax=ax)
    ax.set_title("(d) Best-rigour share by taxonomy", weight="bold", pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("Issue category")
    ax.tick_params(axis="y", rotation=0)


def _panel_taxonomy8(ax) -> None:
    """Best-rigour share across the eight shared-backbone systems."""
    mat = build_share_matrix(load_records(), n_categories=8)
    mat = mat[[column for column in mat.columns if not column.endswith("-native")]]
    cmap = LinearSegmentedColormap.from_list("critic_tax10", ["#FBF7F0", "#CDDCF1", BLUE])
    sns.heatmap(mat, cmap=cmap, annot=True, fmt=".0f", linewidths=1.0, linecolor="white",
                vmin=0, vmax=100, cbar_kws={"shrink": 0.62, "label": "Best-rigour (%)"},
                annot_kws={"fontsize": 5.6}, ax=ax)
    ax.set_title("(b) Best-rigour share by taxonomy",
                 weight="bold", pad=6)
    ax.set_xlabel("")
    ax.set_ylabel("Issue category")
    ax.tick_params(axis="y", rotation=0, labelsize=6.5)
    ax.tick_params(axis="x", rotation=25, labelsize=5.8)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")


def _outline_pdf_fonts(path: Path) -> None:
    """Convert plot text to vector outlines for portable PDF text."""
    outlined = path.with_name(f"{path.stem}.outlined.pdf")
    subprocess.run(
        [
            "gs", "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
            "-dCompatibilityLevel=1.5", "-dNoOutputFonts",
            "-dPDFSETTINGS=/prepress", f"-sOutputFile={outlined}", str(path),
        ],
        check=True,
    )
    outlined.replace(path)


def main() -> None:
    setup_style()
    plt.rcParams.update({
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    })
    _, issue_df, _ = load_matrices()
    metrics = load_scale_metrics()

    fig = plt.figure(figsize=(7.1, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.35], hspace=0.62, wspace=0.42)
    _panel_coverage(fig.add_subplot(gs[0, 0]), issue_df)
    _panel_severity(fig.add_subplot(gs[0, 1]), metrics)
    _panel_human_salient(fig.add_subplot(gs[0, 2]), metrics)
    _panel_taxonomy8(fig.add_subplot(gs[1, :]))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.93, bottom=0.10)
    save_fig(fig, FIGURES_DIR / "fig_analysis_grid.pdf")

    # Standalone panels for the compact 2x3 main-paper composite.
    fig, ax = plt.subplots(figsize=(2.25, 1.90))
    _panel_severity(ax, metrics)
    ax.set_title("")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    ax.legend(handles, labels, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.20), frameon=False, fontsize=5.2,
              handlelength=1.1, columnspacing=1.15, handletextpad=0.4,
              borderaxespad=0.0)
    # Each tick uses two compact horizontal lines: category, then sample size.
    ax.set_xticklabels([
        "Core\n($n$=1,313)",
        "Important\n($n$=2,713)",
        "Secondary\n($n$=572)",
    ], rotation=0, ha="center")
    ax.tick_params(axis="x", labelsize=5.5, pad=2)
    fig.text(0.5, 0.94, "(e) Recall by severity (n=100)", ha="center", va="top", fontsize=8, weight="bold")
    fig.subplots_adjust(left=0.26, right=0.95, top=0.75, bottom=0.22)
    fig.savefig(FIGURES_DIR / "fig_page6_severity.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.25, 1.90))
    _panel_heldout_overlap(ax)
    ax.set_title("")
    ax.set_xlabel("Held-out overlap (%)")
    fig.text(0.5, 0.94, "(f) Source holdout (n=30)", ha="center", va="top", fontsize=8, weight="bold")
    fig.subplots_adjust(left=0.35, right=0.95, top=0.80, bottom=0.27)
    fig.savefig(FIGURES_DIR / "fig_page6_human.pdf")
    plt.close(fig)

    # Remaining, non-duplicated panels for the later analysis figure.
    fig, ax = plt.subplots(figsize=(2.70, 2.25))
    _panel_coverage(ax, issue_df)
    ax.set_title("")
    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    ax.legend(handles, labels, frameon=False, fontsize=6.3, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, 1.18),
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.0)
    fig.text(0.5, 0.96, "(a) Coverage profile at scale", ha="center",
             va="top", fontsize=9, weight="bold")
    fig.subplots_adjust(left=0.25, right=0.97, top=0.75, bottom=0.20)
    fig.savefig(FIGURES_DIR / "fig_analysis_coverage.pdf")
    plt.close(fig)
    _outline_pdf_fonts(FIGURES_DIR / "fig_analysis_coverage.pdf")

    fig, ax = plt.subplots(figsize=(5.10, 2.25))
    _panel_taxonomy8(ax)
    ax.set_title("")
    fig.text(0.5, 0.96, "(b) Best-rigour share by taxonomy", ha="center",
             va="top", fontsize=9, weight="bold")
    fig.subplots_adjust(left=0.15, right=0.96, top=0.80, bottom=0.26)
    fig.savefig(FIGURES_DIR / "fig_analysis_taxonomy.pdf")
    fig.savefig(FIGURES_DIR / "fig_analysis_taxonomy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    _outline_pdf_fonts(FIGURES_DIR / "fig_analysis_taxonomy.pdf")
    print(f"Wrote {FIGURES_DIR / 'fig_analysis_taxonomy.png'}")


if __name__ == "__main__":
    main()
