#!/usr/bin/env python3
"""Best-rigour-share-by-taxonomy heatmap for the common-30 backbone.

Consumes a best_rigour re-judge (default: the 10-way re-judge in
Results/frozen/baselines/best_rigour_10_common30_v1/, which adds Reviewer2-native and
DeepReview-native -- run on their own fine-tuned/virgin weights rather than the
gpt-5.4 adaptation -- to the original 8 common-backbone systems), tags each
frozen-union issue with the existing regex taxonomy, and renders a soft-palette
heatmap of best-rigour share per category per system.

MARG-S has no critique text on 5 of the 30 papers (its statuses there were
imputed). Under the low-variance assumption, MARG-S's per-category rate is
estimated over the papers where its text exists (denominator excludes the
text-less papers) and then row-normalised with the other systems, so its share
is extrapolated to the full inventory rather than being biased downward. The
same rule applies to any other system with partial text coverage.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import glob
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from fig_common import (
    BEST_RIGOUR_8_ORDER,
    BEST_RIGOUR_10_ORDER,
    BLUE,
    FIGURES_DIR,
    ROOT,
    save_fig,
    setup_style,
)

sys.path.insert(0, str(ROOT / "Method" / "AGIP"))
from taxonomy import clean_category  # noqa: E402

REJUDGE_DIR_8 = ARTIFACT_ROOT / "Results/frozen/baselines/best_rigour_8_common30_v1"
REJUDGE_DIR_10 = ARTIFACT_ROOT / "Results/frozen/baselines/best_rigour_10_common30_v1"
REJUDGE_DIR = REJUDGE_DIR_10  # default consumer (make_fig_analysis_grid) uses 10-way
N_CATEGORIES = 10


def load_records(rejudge_dir: Path = REJUDGE_DIR, order: list[str] = BEST_RIGOUR_10_ORDER) -> pd.DataFrame:
    winner_field = "best_rigour_10" if rejudge_dir == REJUDGE_DIR_10 else "best_rigour_8"
    rows = []
    for f in glob.glob(str(rejudge_dir / "*.json")):
        if f.endswith("summary.json"):
            continue
        d = json.load(open(f, encoding="utf-8"))
        text_present = {s for s in order if s not in d.get("missing_streams", [])}
        for iss in d["issues"]:
            _, cat = clean_category(iss["topic"])
            rows.append({
                "paper_id": d["paper_id"],
                "category": cat,
                "winner": iss[winner_field],
                "text_present": text_present,
            })
    return pd.DataFrame(rows)


def build_share_matrix(df: pd.DataFrame, n_categories: int = N_CATEGORIES,
                        systems: list[str] = BEST_RIGOUR_10_ORDER) -> pd.DataFrame:
    cat_order = df["category"].value_counts().index.tolist()[:n_categories]
    out = {}
    for cat in cat_order:
        grp = df[df["category"].eq(cat)]
        n = len(grp)
        rates = {}
        for s in systems:
            wins = int((grp["winner"] == s).sum())
            # Denominator: issues where this system had text (could win). For the
            # seven full-text systems this is all issues in the category; for
            # MARG-S it excludes the text-less papers (extrapolation).
            den = int(grp["text_present"].apply(lambda tp: s in tp).sum())
            rates[s] = (wins / den) if den else 0.0
        total = sum(rates.values())
        # Row-normalise the extrapolated rates back to a 100% share.
        out[cat] = {s: (100.0 * rates[s] / total if total else 0.0) for s in systems}
    return pd.DataFrame(out).T[systems]


def main() -> None:
    setup_style()
    plt.rcParams.update({"axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7.5})
    df = load_records()
    mat = build_share_matrix(df)

    cmap = LinearSegmentedColormap.from_list("critic_tax10", ["#FBF7F0", "#CDDCF1", BLUE])
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    sns.heatmap(mat, cmap=cmap, annot=True, fmt=".0f", linewidths=1.0, linecolor="white",
                vmin=0, vmax=100, cbar_kws={"shrink": 0.72, "label": "Best-rigour share (%)"},
                annot_kws={"fontsize": 6.5}, ax=ax)
    ax.set_title("Best-rigour share by issue taxonomy — ten common-backbone systems\n"
                 "(includes Reviewer2-native and DeepReview-native on their own weights)",
                 weight="bold", pad=8, fontsize=8.5)
    ax.set_xlabel("")
    ax.set_ylabel("Issue category")
    ax.tick_params(axis="y", rotation=0)
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    save_fig(fig, FIGURES_DIR / "fig_taxonomy10.pdf")

    # Also render a PNG for quick viewing (replaces any prior 8-way PNG export).
    fig.savefig(FIGURES_DIR / "fig_taxonomy10.png", dpi=200, bbox_inches="tight")
    print(f"Wrote {FIGURES_DIR / 'fig_taxonomy10.png'}")


if __name__ == "__main__":
    main()
