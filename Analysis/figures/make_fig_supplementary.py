#!/usr/bin/env python3
"""Generate setup, coverage, and appendix figures for the critique study."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from fig_common import (
    BLUE,
    CAUGHT,
    CLAUDE,
    DECISION_COLORS,
    DECISION_FILLS,
    DECISION_LABELS,
    DECISION_ORDER,
    FIGURES_DIR,
    GRAY_DARK,
    GREEN,
    GRID,
    MISSED,
    ORANGE,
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
)

from fig_common import method_slug, percent


def plot_dataset_overview(paper_df: pd.DataFrame) -> None:
    counts = paper_df["decision"].value_counts().reindex(DECISION_ORDER)
    medians, q1s, q3s = [], [], []
    colors = [BLUE] * len(DECISION_ORDER)
    for decision in DECISION_ORDER:
        values = paper_df.loc[paper_df["decision"].eq(decision), "n_issues"].to_numpy()
        medians.append(float(np.median(values)))
        q1s.append(float(np.percentile(values, 25)))
        q3s.append(float(np.percentile(values, 75)))

    x = np.arange(len(DECISION_ORDER))
    labels = [
        f"{DECISION_LABELS[d]}\n(n={int(counts[d])})" for d in DECISION_ORDER
    ]

    fig, ax = plt.subplots(figsize=(2.25, 1.90))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    bars = ax.bar(
        x,
        medians,
        color=colors,
        width=0.58,
        edgecolor="white",
        linewidth=0.9,
        zorder=3,
    )
    ax.errorbar(
        x,
        medians,
        yerr=[np.array(medians) - np.array(q1s), np.array(q3s) - np.array(medians)],
        fmt="none",
        ecolor=GRAY_DARK,
        elinewidth=0.9,
        capsize=2.8,
        capthick=0.9,
        alpha=0.55,
        zorder=4,
    )
    for xi, value, q3 in zip(x, medians, q3s):
        ax.text(
            xi,
            q3 + 0.85,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=6,
            color=GRAY_DARK,
        )

    ax.set_xticks(x, labels)
    ax.set_ylabel("Judged issues / paper (median)")
    ax.set_xlabel("ICLR 2026 decision stratum")
    ax.set_xlim(-0.55, len(DECISION_ORDER) - 0.45)
    ax.set_ylim(38, 54.5)
    ax.set_yticks(np.arange(40, 55, 4))
    ax.grid(axis="y", color=GRID, linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_title("")
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=GRAY_DARK, length=0)

    fig.subplots_adjust(left=0.26, right=0.95, top=0.80, bottom=0.27)
    fig.text(0.5, 0.94, "(d) Evaluation corpus", ha="center", va="top", fontsize=8, weight="bold")
    fig.savefig(FIGURES_DIR / "fig01_dataset_overview.pdf")
    plt.close(fig)


def plot_method_coverage(issue_df: pd.DataFrame) -> None:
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

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    left = np.zeros(len(df))
    for status in status_order:
        vals = df[status].values
        ax.barh(
            df.index,
            vals,
            left=left,
            color=status_colors[status],
            label=status,
            height=0.58,
            edgecolor="white",
            linewidth=0.6,
        )
        left += vals
    ax.set_xlim(0, 108)
    ax.set_xlabel("Share of union issues (%)")
    ax.set_title("Coverage profile (100 papers)", weight="bold")
    ax.legend(frameon=False, fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    for idx, method in enumerate(df.index):
        hit = df.loc[method, "Caught"] + df.loc[method, "Partial"]
        color = SCALE_COLORS[method]
        ax.text(101.5, idx, f"{hit:.1f}%", va="center", ha="left", fontsize=6, color=color, weight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    save_fig(fig, FIGURES_DIR / "fig02_method_coverage.pdf")


def plot_recall_severity_decision_grid(issue_df: pd.DataFrame) -> None:
    counts = (
        issue_df.groupby(["decision", "severity"])
        .size()
        .unstack()
        .reindex(index=DECISION_ORDER, columns=SEVERITY_ORDER)
    )
    cmap = LinearSegmentedColormap.from_list("critic_blue", ["#F4F8FD", "#B9D7FF", BLUE])
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.6))
    for idx, (ax, method) in enumerate(zip(axes.flat, SCALE_METHODS)):
        slug = method_slug(method)
        pivot = (
            issue_df.groupby(["decision", "severity"])[f"{slug}_hit"]
            .mean()
            .mul(100)
            .unstack()
            .reindex(index=DECISION_ORDER, columns=SEVERITY_ORDER)
        )
        annot = pivot.copy().astype(str)
        for r in pivot.index:
            for c in pivot.columns:
                annot.loc[r, c] = f"{pivot.loc[r, c]:.0f}%\n(n={int(counts.loc[r, c])})"
        sns.heatmap(
            pivot,
            annot=annot,
            fmt="",
            cmap=cmap,
            linewidths=0.8,
            linecolor="white",
            vmin=0,
            vmax=100,
            cbar=False,
            annot_kws={"fontsize": 5.5},
            ax=ax,
        )
        ax.set_title(SCALE_LABELS[method], fontsize=7.5, weight="bold", pad=4)
        ax.set_xlabel("Severity" if idx >= 2 else "")
        ax.set_ylabel("Decision" if idx % 2 == 0 else "")
        ax.set_xticklabels(["Core", "Important", "Secondary"], rotation=0)
        ax.set_yticklabels([DECISION_LABELS[d] for d in DECISION_ORDER], rotation=0)
    fig.suptitle("Hit recall by severity and decision stratum", fontsize=8.5, weight="bold", y=1.005)
    fig.subplots_adjust(hspace=0.42, wspace=0.22, top=0.9)
    save_fig(fig, FIGURES_DIR / "fig03_recall_severity_decision_grid.pdf")


def plot_human_alignment(paper_metrics: pd.DataFrame) -> None:
    automated = [m for m in SCALE_METHODS if m != "Human review"]
    align_df = pd.DataFrame(
        {SCALE_LABELS[m]: paper_metrics[f"{method_slug(m)}_human_salient_hit_rate"] for m in automated}
    )
    missed_df = pd.DataFrame(
        {SCALE_LABELS[m]: paper_metrics[f"{method_slug(m)}_human_missed_hit_count"] for m in automated}
    )
    palette = [SCALE_COLORS[SCALE_LABELS[m]] for m in automated]
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(7.1, 2.8))
    for ax, df, ylabel, ylim, title, fmt in [
        (
            ax_left,
            align_df,
            "Human-salient recall (%)",
            (35, 108),
            "(a) Agreement with humans",
            "{:.1f}%",
        ),
        (
            ax_right,
            missed_df,
            "Human-missed hits / paper",
            None,
            "(b) Value beyond humans",
            "{:.0f}",
        ),
    ]:
        sns.boxplot(
            data=df,
            ax=ax,
            palette=palette,
            width=0.45,
            showfliers=False,
            linewidth=0.9,
            boxprops={"edgecolor": GRAY_DARK, "alpha": 0.85},
            medianprops={"color": "#1F2933", "linewidth": 1.4},
        )
        sns.stripplot(
            data=df,
            ax=ax,
            palette=palette,
            size=3.2,
            alpha=0.45,
            edgecolor="white",
            linewidth=0.3,
            jitter=0.16,
        )
        medians = df.median()
        labels = [f"{c}\n{fmt.format(medians[c])}" for c in df.columns]
        ax.set_xticks(range(len(df.columns)))
        ax.set_xticklabels(labels, fontsize=6)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, weight="bold")
        ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    save_fig(fig, FIGURES_DIR / "fig04_human_alignment_scatter.pdf")


def plot_recall_by_severity(issue_df: pd.DataFrame) -> None:
    rows = []
    for sev in SEVERITY_ORDER:
        seg = issue_df[issue_df["severity"].eq(sev)]
        for method in SCALE_METHODS:
            slug = method_slug(method)
            rows.append(
                {
                    "Severity": sev,
                    "Source": SCALE_LABELS[method],
                    "Strict": percent(seg[f"{slug}_caught"].sum(), len(seg)),
                    "Hit": percent(seg[f"{slug}_hit"].sum(), len(seg)),
                    "n": len(seg),
                }
            )
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
    width = 0.18
    x = np.arange(len(SEVERITY_ORDER))
    sev_labels = ["Core\n(n=1,313)", "Important\n(n=2,713)", "Secondary\n(n=572)"]
    for ax, metric in zip(axes, ["Strict", "Hit"]):
        for idx, method in enumerate(SCALE_METHODS):
            label = SCALE_LABELS[method]
            sub = df[df["Source"].eq(label)].set_index("Severity").reindex(SEVERITY_ORDER)
            offset = (idx - 1.5) * width
            bars = ax.bar(
                x + offset,
                sub[metric].values,
                width,
                color=SCALE_COLORS[label],
                label=label,
                edgecolor="white",
                linewidth=0.5,
            )
            for rect, value in zip(bars, sub[metric].values):
                if value > 8:
                    ax.text(
                        rect.get_x() + rect.get_width() / 2,
                        value + 1.0,
                        f"{value:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=5,
                        color=GRAY_DARK,
                    )
        ax.set_xticks(x, sev_labels)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Recall (%)")
        ax.set_title(f"{'Strict' if metric == 'Strict' else 'Hit'} recall by severity", weight="bold")
        ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(frameon=False, fontsize=5.2, ncol=4, loc="upper center", bbox_to_anchor=(1.02, 1.18))
    save_fig(fig, FIGURES_DIR / "fig05_recall_by_severity.pdf")


def plot_taxonomy_heatmap(issue_df: pd.DataFrame) -> None:
    cat_order = issue_df["category_short"].value_counts().sort_values(ascending=True).index.tolist()
    data = []
    for cat in cat_order:
        group = issue_df[issue_df["category_short"].eq(cat)]
        row = {"category": cat}
        for method in SCALE_METHODS:
            row[SCALE_LABELS[method]] = percent(group["best_rigour"].eq(method).sum(), len(group))
        data.append(row)
    df = pd.DataFrame(data).set_index("category")
    cmap = LinearSegmentedColormap.from_list("critic_tax", ["#F9FAFB", "#DDEBFF", BLUE])
    fig, ax = plt.subplots(figsize=(4.8, 5.8))
    sns.heatmap(
        df,
        cmap=cmap,
        annot=True,
        fmt=".0f",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Best-rigour share (%)"},
        annot_kws={"fontsize": 5.5},
        ax=ax,
    )
    ax.set_title("Best-rigour share by taxonomy", weight="bold")
    ax.set_xlabel("Source")
    ax.set_ylabel("Issue taxonomy")
    save_fig(fig, FIGURES_DIR / "fig06_taxonomy_best_rigour_heatmap.pdf")


def plot_error_surface_grid(issue_df: pd.DataFrame) -> None:
    cat_order = issue_df["category_short"].value_counts().index.tolist()[:10]
    miss_rows, part_rows = [], []
    for cat in cat_order:
        group = issue_df[issue_df["category_short"].eq(cat)]
        n = len(group)
        label = f"{cat} (n={n})"
        miss = {"Taxonomy": label}
        part = {"Taxonomy": label}
        for method in SCALE_METHODS:
            slug = method_slug(method)
            miss[SCALE_LABELS[method]] = percent(group[f"{slug}_status"].eq("Missed").sum(), n)
            part[SCALE_LABELS[method]] = percent(group[f"{slug}_status"].eq("Partial").sum(), n)
        miss_rows.append(miss)
        part_rows.append(part)
    miss_df = pd.DataFrame(miss_rows).set_index("Taxonomy")
    part_df = pd.DataFrame(part_rows).set_index("Taxonomy")
    miss_cmap = LinearSegmentedColormap.from_list("miss", ["#FBF6F2", "#F6CFC0", CLAUDE])
    part_cmap = LinearSegmentedColormap.from_list("part", ["#FCFAF1", "#F5E2A7", ORANGE])
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(7.1, 4.2), sharey=True)
    for ax, data, cmap, title in [
        (ax_left, miss_df, miss_cmap, "(a) Missed rate"),
        (ax_right, part_df, part_cmap, "(b) Partial rate"),
    ]:
        sns.heatmap(
            data,
            annot=True,
            fmt=".0f",
            cmap=cmap,
            linewidths=0.8,
            linecolor="white",
            cbar_kws={"shrink": 0.75},
            vmin=0,
            annot_kws={"fontsize": 5.5},
            ax=ax,
        )
        ax.set_title(title, weight="bold")
        ax.set_xlabel("Source")
    ax_left.set_ylabel("Taxonomy")
    ax_right.set_ylabel("")
    save_fig(fig, FIGURES_DIR / "fig07_error_surface_grid.pdf")


def plot_unique_issue_landscape(issue_df: pd.DataFrame) -> None:
    metrics = load_scale_metrics()
    methods = ["AGIP", "GPT", "Claude"]
    unique_hits = []
    for method in SCALE_METHODS:
        if method == "Human review":
            continue
        slug = method_slug(method)
        mask = issue_df[f"{slug}_hit"] & ~issue_df["human_hit"]
        unique_hits.append(
            {
                "Source": SCALE_LABELS[method],
                "Unique hits": int(mask.sum()),
                "Share (%)": percent(mask.sum(), len(issue_df)),
            }
        )
    df = pd.DataFrame(unique_hits)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(7.1, 2.6))
    colors = [SCALE_COLORS[row["Source"]] for _, row in df.iterrows()]
    ax_left.barh(df["Source"], df["Unique hits"], color=colors, height=0.55)
    ax_left.set_xlabel("Human-missed hits recovered")
    ax_left.set_title("(a) Beyond public reviewers", weight="bold")
    for yi, value in enumerate(df["Unique hits"]):
        ax_left.text(value + 20, yi, f"{value:,}", va="center", fontsize=5.8)
    ax_right.bar(df["Source"], df["Share (%)"], color=colors, width=0.55)
    ax_right.set_ylabel("Share of union (%)")
    ax_right.set_title("(b) Recovery density", weight="bold")
    for bar, value in zip(ax_right.patches, df["Share (%)"]):
        ax_right.text(bar.get_x() + bar.get_width() / 2, value + 0.2, f"{value:.1f}", ha="center", fontsize=5.8)
    for ax in (ax_left, ax_right):
        ax.grid(axis="x" if ax is ax_left else "y", color=GRID, linewidth=0.5, alpha=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle(
        f"AGIP-only discoveries: {metrics['e3_unique_hit_count']} issues "
        f"({metrics['e3_unique_hit_share']:.1f}% of union)",
        fontsize=7.5,
        weight="bold",
        y=1.03,
    )
    save_fig(fig, FIGURES_DIR / "fig08_unique_issue_landscape.pdf")


def main() -> None:
    setup_style()
    paper_df, issue_df, paper_metrics = load_matrices()
    plot_dataset_overview(paper_df)
    plot_method_coverage(issue_df)
    plot_recall_severity_decision_grid(issue_df)
    plot_human_alignment(paper_metrics)
    plot_recall_by_severity(issue_df)
    plot_taxonomy_heatmap(issue_df)
    plot_error_surface_grid(issue_df)
    plot_unique_issue_landscape(issue_df)


if __name__ == "__main__":
    main()
