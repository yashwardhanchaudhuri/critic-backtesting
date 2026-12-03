#!/usr/bin/env python3
"""Generate the issue-level backtesting protocol figure."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle


OUT = ARTIFACT_ROOT / "Results/generated/figures" / "fig00_backtest_protocol.pdf"
COLUMN_OUT = ARTIFACT_ROOT / "Results/generated/figures" / "fig00_backtest_protocol_column.pdf"
WIDE_OUT = ARTIFACT_ROOT / "Results/generated/figures" / "fig00_backtest_protocol_wide.pdf"

BLUE = "#1769C2"
BLUE_DARK = "#0B4F9C"
BLUE_PALE = "#D9ECFF"
ORANGE = "#E36A17"
GRAY = "#98A2B3"
GRAY_DARK = "#475467"
GRID = "#D0D5DD"
WHITE = "#FFFFFF"
MUTED = "#667085"

STAGE_ICON_KINDS = ["doc", "pen", "scale", "lock", "chart"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def rounded_box(ax, x, y, width, height, *, face=WHITE, edge=GRID, linewidth=0.9):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0,rounding_size=0.04",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=2,
    )
    ax.add_patch(patch)


def flow_arrow(ax, x0, x1, y, *, color=GRAY_DARK, linewidth=1.15):
    head = 0.09
    ax.plot([x0, x1 - head], [y, y], color=color, linewidth=linewidth, solid_capstyle="round", zorder=1)
    ax.add_patch(
        FancyArrowPatch(
            (x1 - head, y),
            (x1, y),
            arrowstyle="-|>",
            mutation_scale=11,
            color=color,
            linewidth=linewidth,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def flow_arrow_vertical(ax, x, y0, y1, *, color=GRAY, linewidth=1.0):
    head = 0.08
    ax.plot([x, x], [y0, y1 + head], color=color, linewidth=linewidth, solid_capstyle="round", zorder=1)
    ax.add_patch(
        FancyArrowPatch(
            (x, y1 + head),
            (x, y1),
            arrowstyle="-|>",
            mutation_scale=10,
            color=color,
            linewidth=linewidth,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def icon_badge(ax, cx, cy, kind, *, color=BLUE, radius=0.11):
    circle = Circle((cx, cy), radius, facecolor=color, edgecolor=color, linewidth=0, zorder=5)
    ax.add_patch(circle)
    s = 0.052
    lw = 1.05
    if kind == "doc":
        rounded_box(ax, cx - s * 0.65, cy - s * 0.75, s * 1.3, s * 1.5, face=WHITE, edge=WHITE, linewidth=lw)
        ax.plot([cx + s * 0.1, cx + s * 0.55], [cy + s * 0.45, cy + s * 0.05], color=color, linewidth=lw, zorder=6)
    elif kind == "pen":
        ax.plot([cx - s * 0.8, cx + s * 0.7], [cy - s * 0.7, cy + s * 0.8], color=WHITE, linewidth=lw + 0.1, zorder=6)
        ax.plot(cx + s * 0.7, cy + s * 0.8, marker=">", color=WHITE, markersize=4.5, zorder=6)
    elif kind == "scale":
        ax.plot([cx - s, cx + s], [cy + s * 0.55, cy + s * 0.55], color=WHITE, linewidth=lw, zorder=6)
        ax.plot([cx, cx], [cy + s * 0.55, cy - s * 0.35], color=WHITE, linewidth=lw, zorder=6)
        ax.plot([cx - s * 0.75, cx + s * 0.75], [cy - s * 0.35, cy - s * 0.35], color=WHITE, linewidth=lw, zorder=6)
        ax.plot([cx - s * 0.75, cx + s * 0.75], [cy - s * 0.75, cy - s * 0.75], color=WHITE, linewidth=lw, zorder=6)
    elif kind == "lock":
        ax.plot([cx - s * 0.45, cx + s * 0.45], [cy - s * 0.75, cy - s * 0.75], color=WHITE, linewidth=lw, zorder=6)
        ax.plot([cx - s * 0.45, cx + s * 0.45], [cy - s * 0.75, cy + s * 0.15], color=WHITE, linewidth=lw, zorder=6)
        ax.plot([cx - s * 0.45, cx - s * 0.45], [cy - s * 0.75, cy - s * 0.15], color=WHITE, linewidth=lw, zorder=6)
        ax.plot([cx + s * 0.45, cx + s * 0.45], [cy - s * 0.75, cy + s * 0.15], color=WHITE, linewidth=lw, zorder=6)
        ax.plot([cx - s * 0.28, cx + s * 0.28], [cy + s * 0.15, cy + s * 0.15], color=WHITE, linewidth=lw, zorder=6)
    elif kind == "chart":
        for offset, h in [(-0.55, 0.45), (0.0, 0.85), (0.55, 0.65)]:
            ax.plot([cx + s * offset, cx + s * offset], [cy - s * 0.75, cy - s * 0.75 + s * h], color=WHITE, linewidth=lw + 0.1, zorder=6)


def draw_stage(
    ax,
    x,
    y,
    width,
    height,
    kind,
    title,
    lines,
    *,
    accent=BLUE,
    accent_face=BLUE_PALE,
    header_y,
):
    rounded_box(ax, x, y, width, height, face=accent_face if accent_face else WHITE, edge=GRID)
    ax.plot([x, x], [y, y + height], color=accent, linewidth=2.4, solid_capstyle="round", zorder=3)

    divider_y = header_y - 0.15
    icon_badge(ax, x + 0.16, header_y, kind, color=accent)

    title_x = x + 0.33
    title_max = x + width - 0.10
    ax.text(
        title_x,
        header_y,
        title,
        ha="left",
        va="center",
        fontsize=6.2,
        color=GRAY_DARK,
        weight="bold",
        clip_on=True,
        zorder=6,
    )
    ax.plot([x + 0.08, x + width - 0.08], [divider_y, divider_y], color=GRID, linewidth=0.6, zorder=3)

    text_left = x + 0.10
    text_right = x + width - 0.12
    slot_gap = 0.168
    start_y = divider_y - 0.12
    for index, line in enumerate(lines[:2]):
        ax.text(
            text_left,
            start_y - index * slot_gap,
            line,
            ha="left",
            va="top",
            fontsize=5.2 if index else 5.4,
            color=GRAY_DARK if index == 0 else MUTED,
            clip_on=True,
            zorder=6,
        )
    # invisible clip guide keeps long strings inside the box in some backends
    ax.plot([text_left, text_right], [y + 0.08, y + 0.08], color=WHITE, linewidth=0, zorder=0)


def make_backtest_protocol() -> None:
    width, height = 7.1, 2.12
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    margin = 0.06
    arrow_gap = 0.34
    n_stages = 5
    box_w = (width - 2 * margin - (n_stages - 1) * arrow_gap) / n_stages
    box_h = 1.36
    box_y = 0.46
    header_y = box_y + box_h - 0.18

    stages = [
        (STAGE_ICON_KINDS[0], "Input corpus", ["Post-cutoff papers + reviews", "After model cutoffs"], GRAY_DARK, WHITE),
        (STAGE_ICON_KINDS[1], "Generate critiques", ["Manuscript-only critics", "One concern per bullet"], BLUE, BLUE_PALE),
        (STAGE_ICON_KINDS[2], "Blind judge", ["Hidden source names", "Full / partial / miss"], ORANGE, "#FFF4EC"),
        (STAGE_ICON_KINDS[3], "Freeze targets", ["Issue list locked first", "No self-grading"], BLUE_DARK, BLUE_PALE),
        (STAGE_ICON_KINDS[4], "Measure recovery", ["Recall on shared list", "Strict, hit, weighted"], GRAY_DARK, WHITE),
    ]

    xs = []
    for index, (kind, title, lines, accent, accent_face) in enumerate(stages):
        x = margin + index * (box_w + arrow_gap)
        xs.append(x)
        draw_stage(
            ax,
            x,
            box_y,
            box_w,
            box_h,
            kind,
            title,
            lines,
            accent=accent,
            accent_face=accent_face,
            header_y=header_y,
        )

    arrow_y = box_y + box_h / 2
    for index in range(n_stages - 1):
        x0 = xs[index] + box_w + 0.06
        x1 = xs[index + 1] - 0.06
        flow_arrow(ax, x0, x1, arrow_y)

    ax.text(
        width / 2,
        0.14,
        "Venue reviews withheld from all automated critics during generation.",
        ha="center",
        va="center",
        fontsize=5.4,
        color=MUTED,
        style="italic",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.05)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {OUT}")


def make_backtest_protocol_column() -> None:
    W, H = 3.5, 6.1
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    CAUGHT = "#3F7D53"
    PARTIAL = "#D8A93C"
    MISSED = "#B44B3C"
    PURPLE = "#6941C6"
    INK = "#1D2939"
    HAIR = "#C4CBD6"
    # generic, scalable source palette (Human + N automated models)
    src_colors = [INK, BLUE, PURPLE, ORANGE]

    def rbox(x, y, w, h, *, edge=INK, face=WHITE, lw=0.9, rounding=0.055):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0,rounding_size={rounding}",
                facecolor=face, edgecolor=edge, linewidth=lw,
                mutation_aspect=w / max(h, 1e-6),
                zorder=2,
            )
        )

    def curve(x0, y0, x1, y1, *, rad=0.0, color=HAIR, lw=0.9, head=False):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1),
                arrowstyle="-|>" if head else "-",
                mutation_scale=9 if head else 1,
                connectionstyle=f"arc3,rad={rad}",
                color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=1,
            )
        )

    def spine(x, y0, y1, color=INK, lw=1.0):
        curve(x, y0, x, y1, rad=0.0, color=color, lw=lw, head=True)

    def seg(x0, y0, x1, y1, *, color=GRAY_DARK, lw=0.9):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=1)

    FULL_X = 0.18
    FULL_W = W - 0.36
    ELL = GRAY_DARK  # ellipses: darker + larger so they are clearly visible

    def ellipsis(x, y, size=9.5):
        ax.text(x, y, r"$\cdots$", ha="center", va="center", fontsize=size, color=ELL, weight="bold", zorder=6)

    BUS = GRAY_DARK

    # --- input paper (source of every stream) ---
    pin_h = 0.48
    pin_y = H - 0.10 - pin_h
    rbox(FULL_X, pin_y, FULL_W, pin_h, edge=GRAY_DARK, face="#EEF1F5", lw=1.2)
    ax.text(W / 2, pin_y + pin_h - 0.17, "Input paper", ha="center", va="center", fontsize=7.4, color=INK, weight="bold")
    ax.text(W / 2, pin_y + pin_h - 0.34, "post-cutoff; venue reviews withheld", ha="center", va="center", fontsize=5.8, color=MUTED)

    # --- source chips: Human + Model 1 .. Model N (scalable) ---
    labels = ["Human", "Model 1", "Model 2", r"Model $N$"]
    mx, gap = 0.14, 0.22
    chip_w = (W - 2 * mx - 3 * gap) / 4
    chip_h = 0.40
    chip_top = pin_y - 0.42
    chip_y = chip_top - chip_h
    centers = []
    for i, s in enumerate(labels):
        x = mx + i * (chip_w + gap)
        c = src_colors[i]
        rbox(x, chip_y, chip_w, chip_h, edge=c, face=WHITE, lw=1.2, rounding=0.11)
        ax.text(x + chip_w / 2, chip_y + chip_h / 2, s, ha="center", va="center", fontsize=6.4, color=c, weight="bold")
        centers.append(x + chip_w / 2)
    ellipsis((centers[2] + centers[3]) / 2, chip_y + chip_h / 2, size=9.5)

    # --- fan-out bus (right angles): paper -> each source ---
    rail_out_y = pin_y - 0.22
    seg(W / 2, pin_y - 0.005, W / 2, rail_out_y, color=BUS, lw=1.0)
    seg(centers[0], rail_out_y, centers[-1], rail_out_y, color=BUS, lw=1.0)
    for cx in centers:
        spine(cx, rail_out_y, chip_top + 0.005, color=BUS, lw=1.0)

    # --- fan-in bus (right angles): each source -> judge ---
    rail_in_y = chip_y - 0.26
    for cx in centers:
        seg(cx, chip_y - 0.005, cx, rail_in_y, color=BUS, lw=1.0)
    seg(centers[0], rail_in_y, centers[-1], rail_in_y, color=BUS, lw=1.0)
    # parsing note sits on a white mask so the bus reads behind it
    ax.text(
        W / 2, (chip_y + rail_in_y) / 2, "each stream parsed into atomic concerns",
        ha="center", va="center", fontsize=5.6, color=MUTED, zorder=6,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor="none"),
    )

    # --- judge box (rounded, with constraints) ---
    judge_top = rail_in_y - 0.14
    judge_h = 0.56
    judge_y = judge_top - judge_h
    jx, jw = FULL_X, FULL_W
    spine(W / 2, rail_in_y, judge_top + 0.005, color=BUS, lw=1.0)
    rbox(jx, judge_y, jw, judge_h, edge=ORANGE, face="#FDF3EC", lw=1.2)
    ax.text(jx + 0.14, judge_y + judge_h - 0.15, "Blinded meta-judge", ha="left", va="center", fontsize=6.9, color=INK, weight="bold")
    ax.text(jx + 0.14, judge_y + judge_h - 0.31, "source-blind held-out adjudicator", ha="left", va="center", fontsize=5.7, color=MUTED)
    ax.text(jx + 0.14, judge_y + judge_h - 0.45, "merges duplicates · caught / partial / missed", ha="left", va="center", fontsize=5.7, color=MUTED)

    # --- frozen inventory (rounded, with constraints) ---
    inv_top = judge_y - 0.17
    inv_h = 0.56
    inv_y = inv_top - inv_h
    ix, iw = FULL_X, FULL_W
    spine(W / 2, judge_y, inv_top + 0.005, color=INK, lw=1.1)
    rbox(ix, inv_y, iw, inv_h, edge=BLUE_DARK, face="#EDF3FB", lw=1.2)
    ax.text(ix + 0.14, inv_y + inv_h - 0.15, "Frozen inventory", ha="left", va="center", fontsize=6.9, color=INK, weight="bold")
    ax.text(ix + 0.14, inv_y + inv_h - 0.31, "deduplicated union of all streams", ha="left", va="center", fontsize=5.7, color=MUTED)
    ax.text(ix + 0.14, inv_y + inv_h - 0.45, "locked before scoring · no self-expansion", ha="left", va="center", fontsize=5.7, color=MUTED)

    # --- scoring matrix (the core artifact) ---
    spine(W / 2, inv_y, inv_y - 0.16, color=INK, lw=1.1)
    ax.text(W / 2, inv_y - 0.33, "score every (issue, source) pair", ha="center", va="center", fontsize=6.4, color=INK, weight="bold")

    cols = ["Hum", "M1", "M2", r"M$N$"]
    cell = 0.34
    gapE = 0.24  # extra gap to fit the column ellipsis
    grid_w = 4 * cell + gapE
    grid_x0 = (W - grid_w) / 2 + 0.11
    col_x = [grid_x0, grid_x0 + cell, grid_x0 + 2 * cell, grid_x0 + 3 * cell + gapE]
    ell_x = grid_x0 + 3 * cell + gapE / 2
    grid_top = inv_y - 0.62
    for j, ch in enumerate(cols):
        ax.text(col_x[j] + cell / 2, grid_top + 0.11, ch, ha="center", va="center", fontsize=5.9, color=src_colors[j], weight="bold")
    ellipsis(ell_x, grid_top + 0.11, size=8.5)
    C, P, M = CAUGHT, PARTIAL, MISSED
    pattern = [
        [C, C, P, C],
        [M, C, C, P],
        [P, C, M, C],
        [M, P, C, C],
    ]
    pad = 0.035
    for r, row in enumerate(pattern):
        yy = grid_top - (r + 1) * cell
        ax.text(grid_x0 - 0.11, yy + cell / 2, f"$i_{{{r+1}}}$", ha="right", va="center", fontsize=5.9, color=INK)
        for j, col in enumerate(row):
            ax.add_patch(
                FancyBboxPatch(
                    (col_x[j] + pad, yy + pad), cell - 2 * pad, cell - 2 * pad,
                    boxstyle="round,pad=0,rounding_size=0.05",
                    facecolor=col, edgecolor=WHITE, linewidth=0.9, zorder=3,
                )
            )
        ellipsis(ell_x, yy + cell / 2, size=8.5)
    grid_bottom = grid_top - len(pattern) * cell

    # legend (inline, compact)
    leg_y = grid_bottom - 0.18
    leg_items = [("Caught", CAUGHT), ("Partial", PARTIAL), ("Missed", MISSED)]
    sw = 0.13
    unit = sw + 0.05 + 0.40
    lx = (W - unit * len(leg_items)) / 2
    for label, col in leg_items:
        ax.add_patch(
            FancyBboxPatch(
                (lx, leg_y - sw / 2), sw, sw,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor=col, edgecolor=WHITE, linewidth=0.6, zorder=3,
            )
        )
        ax.text(lx + sw + 0.05, leg_y, label, ha="left", va="center", fontsize=5.7, color=INK)
        lx += unit

    # --- footer: metrics + controls (rounded) ---
    foot_h = 0.50
    foot_y = leg_y - 0.17 - foot_h
    fx, fw = FULL_X, FULL_W
    rbox(fx, foot_y, fw, foot_h, edge=HAIR, face="#F5F7FA", lw=0.9)
    ax.text(fx + 0.14, foot_y + foot_h / 2 + 0.08, "recall:  strict  ·  hit  ·  weighted", ha="left", va="center", fontsize=6.0, color=INK, weight="bold")
    ax.text(fx + 0.14, foot_y + foot_h / 2 - 0.11, r"controls:  symmetric source holdout  ·  human-salient slice", ha="left", va="center", fontsize=5.4, color=MUTED)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    COLUMN_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(COLUMN_OUT, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {COLUMN_OUT}")


def make_backtest_protocol_wide() -> None:
    make_backtest_protocol()
    WIDE_OUT.write_bytes(OUT.read_bytes())
    print(f"Wrote {WIDE_OUT}")


def main() -> None:
    setup_style()
    make_backtest_protocol()
    make_backtest_protocol_column()
    make_backtest_protocol_wide()
    from make_fig_backtest_protocol_neutral import generate
    generate()


if __name__ == "__main__":
    main()
