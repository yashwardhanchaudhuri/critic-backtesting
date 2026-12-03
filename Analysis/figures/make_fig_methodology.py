#!/usr/bin/env python3
"""Generate the AGIP abstract-guided critique architecture figures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


OUT = ARTIFACT_ROOT / "Results/generated/figures" / "fig00_methodology_pipeline.pdf"
OVERVIEW_OUT = ARTIFACT_ROOT / "Results/generated/figures" / "fig00_overview_column.pdf"

INK = "#172033"
BLACK = "#000000"
MUTED = "#667085"
LINE = "#B8C0CC"
WHITE = "#FFFFFF"
PAPER = "#F8FAFC"
BLUE = "#1769C2"
BLUE_DARK = "#0B4F9C"
BLUE_PALE = "#EAF4FF"
ORANGE = "#E36A17"
ORANGE_PALE = "#FFF1E7"
GREEN = "#237A43"
GREEN_PALE = "#EAF7EF"


def box(ax, x, y, width, height, *, face=WHITE, edge=LINE, linewidth=0.8, radius=0.035):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=2,
    )
    ax.add_patch(patch)


def text(ax, x, y, value, *, size=7, color=INK, weight="regular", align="center"):
    ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=align,
        va="center",
        linespacing=1.15,
        zorder=4,
    )


def arrow(ax, start, end, *, color=MUTED, linewidth=1.1):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            color=color,
            linewidth=linewidth,
            shrinkA=1,
            shrinkB=1,
            zorder=5,
        )
    )


def divider(ax, x0, x1, y, *, color=LINE):
    ax.plot([x0, x1], [y, y], color=color, linewidth=0.45, zorder=3)


def header(ax, x, y, width, title):
    box(ax, x, y, width, 0.28, face=BLUE_DARK, edge=BLUE_DARK, linewidth=0)
    text(ax, x + width / 2, y + 0.14, title, size=7.2, color=WHITE, weight="bold")


def setup_style():
    for font_path in (
        "/usr/share/fonts/truetype/croscore/Arimo-Regular.ttf",
        "/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf",
    ):
        font_manager.fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arimo"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def stage_box(ax, x, y, width, height, title, *, face, edge, lines, subtitle=None, title_size=5.6, line_size=5.0):
    header_h = 0.22
    box(ax, x, y, width, height, face=face, edge=edge, linewidth=0.9, radius=0.028)
    box(ax, x, y + height, width, header_h, face=edge, edge=edge, linewidth=0, radius=0.028)
    text(ax, x + width / 2, y + height + header_h / 2, title, size=title_size, color=WHITE, weight="bold")
    if subtitle:
        text(ax, x + width / 2, y + height - 0.12, subtitle, size=4.6, color=edge, weight="bold")
        divider(ax, x + 0.08, x + width - 0.08, y + height - 0.24, color=edge)
        start_y = y + height - 0.36
    else:
        divider(ax, x + 0.08, x + width - 0.08, y + height - 0.12, color=edge)
        start_y = y + height - 0.24
    line_gap = min(0.15, (height - 0.28) / max(len(lines), 1))
    for index, line in enumerate(lines):
        text(
            ax,
            x + 0.10,
            start_y - index * line_gap,
            f"•  {line}",
            size=line_size,
            color=INK if index == 0 else MUTED,
            align="left",
        )


def pass_bracket(ax, x0, x1, y, label, *, color):
    tick = 0.055
    ax.plot([x0, x0, x1, x1], [y + tick, y, y, y + tick], color=color, linewidth=0.75, zorder=1)
    text(ax, (x0 + x1) / 2, y - 0.055, label, size=4.9, color=color)


# --- small vector glyphs (drawn, not emoji, so they survive PDF fonttype 42) ---
def icon_doc(ax, cx, cy, h, color, *, lines=3, lw=0.9):
    """A page with a folded corner and a few text lines."""
    w = 0.80 * h
    fold = 0.30 * h
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(Polygon(
        [(x0, y0), (x0, y0 + h), (x0 + w - fold, y0 + h),
         (x0 + w, y0 + h - fold), (x0 + w, y0)],
        closed=True, facecolor=WHITE, edgecolor=color, linewidth=lw, zorder=6,
        joinstyle="round",
    ))
    ax.plot([x0 + w - fold, x0 + w - fold, x0 + w],
            [y0 + h, y0 + h - fold, y0 + h - fold],
            color=color, lw=lw * 0.8, zorder=6, solid_capstyle="round")
    for i in range(lines):
        ly = y0 + h - fold - 0.14 * h - i * (0.20 * h)
        if ly < y0 + 0.12 * h:
            break
        ax.plot([x0 + 0.18 * w, x0 + 0.82 * w], [ly, ly],
                color=color, lw=lw * 0.7, zorder=6, solid_capstyle="round")


def icon_target(ax, cx, cy, h, color, *, lw=1.0):
    """Concentric rings with a centre dot: what to probe."""
    ax.add_patch(Circle((cx, cy), 0.40 * h, facecolor=WHITE, edgecolor=color, linewidth=lw, zorder=6))
    ax.add_patch(Circle((cx, cy), 0.21 * h, facecolor="none", edgecolor=color, linewidth=lw * 0.9, zorder=6))
    ax.add_patch(Circle((cx, cy), 0.06 * h, facecolor=color, edgecolor=color, linewidth=0, zorder=6))


def icon_lock(ax, cx, cy, h, color, *, lw=2.0):
    """Clear padlock with an open shackle outline and square body."""
    body_w, body_h = 0.66 * h, 0.42 * h
    body_x = cx - body_w / 2
    body_y = cy - 0.26 * h
    shackle_w, shackle_h = 0.38 * h, 0.34 * h
    shackle_y = body_y + body_h
    ax.add_patch(Arc((cx, shackle_y), shackle_w, shackle_h, theta1=0, theta2=180,
                     edgecolor=color, linewidth=lw, zorder=6))
    ax.plot([cx - shackle_w / 2, cx - shackle_w / 2],
            [shackle_y, shackle_y - 0.07 * h], color=color, lw=lw, zorder=6)
    ax.plot([cx + shackle_w / 2, cx + shackle_w / 2],
            [shackle_y, shackle_y - 0.07 * h], color=color, lw=lw, zorder=6)
    ax.add_patch(Rectangle((body_x, body_y), body_w, body_h,
                           facecolor=WHITE, edgecolor=color, linewidth=lw, zorder=6))
    ax.add_patch(Circle((cx, body_y + 0.23 * h), 0.045 * h,
                        facecolor=color, edgecolor=color, zorder=7))
    ax.plot([cx, cx], [body_y + 0.20 * h, body_y + 0.12 * h],
            color=color, lw=lw, zorder=7, solid_capstyle="round")


def icon_lens(ax, cx, cy, h, color, *, lw=1.0):
    """Magnifying glass: guided inspection of the full paper."""
    r = 0.28 * h
    ox, oy = cx - 0.08 * h, cy + 0.08 * h
    ax.add_patch(Circle((ox, oy), r, facecolor=WHITE, edgecolor=color, linewidth=lw, zorder=6))
    hx, hy = ox + r * 0.7071, oy - r * 0.7071
    ax.plot([hx, cx + 0.40 * h], [hy, cy - 0.40 * h],
            color=color, lw=lw * 1.4, zorder=6, solid_capstyle="round")


def icon_list(ax, cx, cy, h, color, *, lw=0.9):
    """A page of bulleted items: the atomic POINTERS."""
    w = 0.80 * h
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                 boxstyle="round,pad=0,rounding_size=0.015",
                 facecolor=WHITE, edgecolor=color, linewidth=lw, zorder=6))
    for i in range(3):
        ly = y0 + h - 0.26 * h - i * 0.26 * h
        ax.add_patch(Circle((x0 + 0.22 * w, ly), 0.045 * h, facecolor=color, edgecolor=color, zorder=6))
        ax.plot([x0 + 0.40 * w, x0 + 0.82 * w], [ly, ly],
                color=color, lw=lw * 0.7, zorder=6, solid_capstyle="round")


def make_overview():
    """Compact single-column overview with square boxes and black line art."""
    W, H = 3.5, 3.70
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    cx = W / 2
    full_x, full_w = 0.16, 3.12
    right_rail = 3.40
    stroke = 2.0

    def rect(x, y, width, height, *, face=WHITE):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=face,
                               edgecolor=BLACK, linewidth=stroke, zorder=2))

    def down(x, y0, y1):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                    mutation_scale=12, color=BLACK,
                                    linewidth=stroke, shrinkA=0, shrinkB=0, zorder=5))

    input_h, input_y, input_w = 0.62, 2.98, 1.50
    left_x, right_x = full_x, W - full_x - input_w
    left_c, right_c = left_x + input_w / 2, right_x + input_w / 2
    rect(left_x, input_y, input_w, input_h)
    icon_doc(ax, left_x + 0.20, input_y + input_h / 2, 0.26, BLACK, lines=2, lw=stroke)
    text(ax, left_x + 0.96, input_y + input_h / 2, "Title +\nabstract",
         size=14, color=INK, weight="bold")
    rect(right_x, input_y, input_w, input_h)
    icon_doc(ax, right_x + 0.20, input_y + input_h / 2, 0.26, BLACK, lines=3, lw=stroke)
    text(ax, right_x + 0.96, input_y + input_h / 2, "Full\nmanuscript",
         size=14, color=INK, weight="bold")

    pass1_top, pass1_h = 2.72, 0.70
    pass1_y = pass1_top - pass1_h
    rect(full_x, pass1_y, full_w, pass1_h, face=ORANGE_PALE)
    icon_target(ax, full_x + 0.27, pass1_y + pass1_h / 2, 0.25, BLACK, lw=stroke)
    text(ax, full_x + 0.50, pass1_y + 0.48, "Pass 1 · Plan inspection",
         size=14, color=INK, weight="bold", align="left")
    text(ax, full_x + 0.50, pass1_y + 0.22, "Assumptions · checkpoints\nFailure modes",
         size=14, color=MUTED, align="left")
    down(left_c, input_y, pass1_top)

    plan_w, plan_h = 2.46, 0.48
    plan_x, plan_top = (W - plan_w) / 2, 1.88
    plan_y = plan_top - plan_h
    down(cx, pass1_y, plan_top)
    rect(plan_x, plan_y, plan_w, plan_h, face="#FCEBDD")
    icon_lock(ax, plan_x + 0.24, plan_y + plan_h / 2, 0.27, BLACK, lw=stroke)
    text(ax, cx + 0.15, plan_y + 0.31, "Frozen plan  π(x)",
         size=14, color=INK, weight="bold")
    text(ax, cx + 0.15, plan_y + 0.12, "Fixed before full paper",
         size=14, color=MUTED)

    pass2_top, pass2_h = 1.26, 0.68
    pass2_y = pass2_top - pass2_h
    down(cx, plan_y, pass2_top)
    rect(full_x, pass2_y, full_w, pass2_h, face=BLUE_PALE)
    icon_lens(ax, full_x + 0.27, pass2_y + pass2_h / 2, 0.25, BLACK, lw=stroke)
    text(ax, full_x + 0.50, pass2_y + 0.45, "Pass 2 · Guided critique",
         size=14, color=INK, weight="bold", align="left")
    text(ax, full_x + 0.50, pass2_y + 0.19, "Verify claims · audit evidence",
         size=14, color=MUTED, align="left")

    route_y = input_y - 0.12
    pass2_mid = pass2_y + pass2_h / 2
    ax.plot([right_c, right_c, right_rail, right_rail],
            [input_y, route_y, route_y, pass2_mid],
            color=BLACK, linewidth=stroke, zorder=1)
    ax.add_patch(FancyArrowPatch((right_rail, pass2_mid),
                                 (full_x + full_w, pass2_mid),
                                 arrowstyle="-|>", mutation_scale=12,
                                 color=BLACK, linewidth=stroke, zorder=5))

    output_top, output_h = 0.44, 0.40
    output_y = output_top - output_h
    down(cx, pass2_y, output_top)
    rect(full_x, output_y, full_w, output_h, face=GREEN_PALE)
    icon_list(ax, full_x + 0.27, output_y + output_h / 2, 0.25, BLACK, lw=stroke)
    text(ax, full_x + 0.50, output_y + 0.27, "Atomic concerns",
         size=14, color=INK, weight="bold", align="left")
    text(ax, full_x + 0.50, output_y + 0.10, "Focus · impact · evidence",
         size=14, color=MUTED, align="left")

    OVERVIEW_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OVERVIEW_OUT)
    plt.close(fig)
    print(f"Wrote {OVERVIEW_OUT}")


def make_methodology():
    width, height = 7.1, 2.75
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    # Figure title.
    text(
        ax,
        width / 2,
        2.64,
        "AGIP: Abstract-Guided Inspection Planner",
        size=10,
        color=BLUE_DARK,
        weight="bold",
    )

    # Input paper.
    box(ax, 0.12, 0.35, 0.82, 2.02, face=PAPER, edge=LINE, linewidth=0.9)
    text(ax, 0.53, 2.15, "Paper", size=8.2, weight="bold")
    divider(ax, 0.22, 0.84, 2.00)
    text(ax, 0.53, 1.77, "Abstract", size=6.5, weight="bold")
    text(ax, 0.53, 1.58, "title + claims", size=5.4, color=MUTED)
    divider(ax, 0.22, 0.84, 1.39)
    text(ax, 0.53, 1.16, "Full paper", size=6.5, weight="bold")
    text(ax, 0.53, 0.98, "methods", size=5.4, color=MUTED)
    text(ax, 0.53, 0.82, "results", size=5.4, color=MUTED)
    text(ax, 0.53, 0.58, "post-cutoff", size=5.2, color=MUTED)

    # Pass 1: inspection-plan induction.
    box(ax, 1.20, 0.35, 1.72, 2.02, face=BLUE_PALE, edge=BLUE, linewidth=1.1)
    header(ax, 1.20, 2.09, 1.72, "PASS 1")
    text(ax, 2.06, 1.91, "Inspection planning", size=6.8, color=BLUE_DARK, weight="bold")
    text(ax, 2.06, 1.73, "abstract only", size=5.4, color=MUTED)
    divider(ax, 1.32, 2.80, 1.61, color=BLUE)
    text(ax, 1.35, 1.45, "Paper-specific plan", size=7.0, color=BLUE_DARK, weight="bold", align="left")

    plan_rows = [
        "Subfield expertise",
        "Claimed mechanism",
        "Critical assumptions",
        "Expert checkpoints",
        "Known failure modes",
    ]
    for index, label in enumerate(plan_rows):
        row_y = 1.25 - index * 0.19
        text(ax, 1.38, row_y, f"•  {label}", size=5.5, color=BLUE, weight="bold", align="left")

    # Inspection-plan artifact: the intentional bridge between passes.
    box(ax, 3.08, 1.03, 0.80, 0.66, face=ORANGE_PALE, edge=ORANGE, linewidth=1.0)
    text(ax, 3.48, 1.49, "PLAN", size=6.3, color=ORANGE, weight="bold")
    text(ax, 3.48, 1.28, "domain lens", size=5.3, color=ORANGE)
    text(ax, 3.48, 1.10, "frozen targets", size=5.3, color=ORANGE)

    # Pass 2: plan-guided extraction.
    box(ax, 4.04, 0.35, 1.72, 2.02, face=BLUE_PALE, edge=BLUE, linewidth=1.1)
    header(ax, 4.04, 2.09, 1.72, "PASS 2")
    text(ax, 4.90, 1.91, "Guided extraction", size=6.8, color=BLUE_DARK, weight="bold")
    text(ax, 4.90, 1.73, "full paper + plan", size=5.4, color=MUTED)
    divider(ax, 4.16, 5.64, 1.61, color=BLUE)
    text(ax, 4.19, 1.45, "Targeted inspection", size=7.0, color=BLUE_DARK, weight="bold", align="left")

    inspection_rows = [
        "Claim verification",
        "Assumption audit",
        "Baseline adequacy",
        "Evidence sufficiency",
        "Scope and validity",
    ]
    for index, label in enumerate(inspection_rows):
        row_y = 1.25 - index * 0.19
        text(ax, 4.22, row_y, f"•  {label}", size=5.5, color=BLUE, weight="bold", align="left")

    # Structured critique output.
    box(ax, 5.98, 0.35, 1.00, 2.02, face=GREEN_PALE, edge=GREEN, linewidth=1.1)
    box(ax, 5.98, 2.09, 1.00, 0.28, face=GREEN, edge=GREEN, linewidth=0)
    text(ax, 6.48, 2.23, "OUTPUT", size=6.5, color=WHITE, weight="bold")
    text(ax, 6.48, 1.91, "Atomic concerns", size=6.2, color=GREEN, weight="bold")
    divider(ax, 6.10, 6.86, 1.76, color=GREEN)

    output_rows = [
        ("Issue", "what is wrong"),
        ("Locus", "where it occurs"),
        ("Impact", "why it matters"),
        ("Evidence", "what resolves it"),
    ]
    for index, (label, description) in enumerate(output_rows):
        row_y = 1.48 - index * 0.31
        text(ax, 6.12, row_y, label, size=5.7, color=GREEN, weight="bold", align="left")
        text(ax, 6.12, row_y - 0.14, description, size=4.7, color=MUTED, align="left")

    # Information flow. All arrows stay in dedicated gutters.
    arrow(ax, (0.94, 1.72), (1.20, 1.72), color=INK)
    text(ax, 1.07, 1.88, "abstract", size=4.7, color=MUTED)

    arrow(ax, (2.92, 1.36), (3.08, 1.36), color=ORANGE)
    arrow(ax, (3.88, 1.36), (4.04, 1.36), color=ORANGE)

    # Full-paper path stays outside the content panels, then enters Pass 2.
    ax.plot(
        [0.53, 0.53, 3.96, 3.96],
        [0.35, 0.18, 0.18, 0.50],
        color=INK,
        linewidth=0.8,
        zorder=4,
    )
    arrow(ax, (3.96, 0.50), (4.04, 0.50), color=INK, linewidth=0.8)
    text(ax, 2.20, 0.08, "full paper", size=4.7, color=MUTED)

    arrow(ax, (5.76, 1.36), (5.98, 1.36), color=GREEN)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"Wrote {OUT}")


def main():
    setup_style()
    make_overview()
    make_methodology()


if __name__ == "__main__":
    main()
