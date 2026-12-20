#!/usr/bin/env python3
"""
generate_v4_1_protocol_fig.py — Reproducible 300-DPI Vector Chronological Protocol Diagram (V4.1)
Matches the exact V4 Measurement figure palette (#104D70, #008172, #BB4A20, #516575, #18364b)
and verified TIME_3 / TIME_4 role boundaries from Measurement_V4/results/TIME_{3,4}/roles.csv.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    }
)

NAVY = "#18364b"
BLUE = "#104D70"
TEAL = "#008172"
AMBER = "#B86B11"
ORANGE = "#BB4A20"
SLATE = "#516575"
PURPLE = "#5B4B8A"


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    title: str,
    lines: list[str],
    title_color: str | None = None,
    title_size: float = 8.4,
    body_size: float = 7.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    n_lines = len(lines)
    if n_lines == 2:
        ax.text(
            cx,
            y + h * 0.74,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color or ec,
            zorder=3,
        )
        ax.text(
            cx,
            y + h * 0.44,
            lines[0],
            ha="center",
            va="center",
            fontsize=body_size,
            color=NAVY,
            zorder=3,
        )
        ax.text(
            cx,
            y + h * 0.19,
            lines[1],
            ha="center",
            va="center",
            fontsize=body_size - 0.25,
            color=SLATE,
            zorder=3,
        )
    else:
        ax.text(
            cx,
            y + h * 0.83,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color or ec,
            zorder=3,
        )
        ys = [0.62, 0.44, 0.27, 0.11]
        for yy, ln in zip(ys, lines):
            ax.text(
                cx,
                y + h * yy,
                ln,
                ha="center",
                va="center",
                fontsize=body_size - 0.15,
                color=NAVY,
                zorder=3,
            )


def draw_arrow(ax, x1: float, x2: float, y: float, label: str = "") -> None:
    ax.annotate(
        "",
        xy=(x2, y),
        xytext=(x1, y),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.34", color=SLATE, lw=1.3),
        zorder=4,
    )
    if label:
        ax.text(
            (x1 + x2) / 2.0,
            y + 0.015,
            label,
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=NAVY,
            fontweight="bold",
            zorder=4,
        )


def build_figure(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.1), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Main Title & Subtitle
    ax.text(
        0.50,
        0.962,
        "Disjoint Four-Role Chronological Evaluation & Selection Protocol (MetroPT-3, 1,516,948 Records)",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.50,
        0.922,
        "Strict temporal order within each split: Fit < Calibration < Validation < Test   (verified guard gaps; zero shared record IDs)",
        ha="center",
        va="center",
        fontsize=8.8,
        color=SLATE,
    )

    # Row geometry for F3 and F4 — generous 0.044 inter-box gap for crisp arrows & labels
    w = 0.178
    gap = 0.044
    xs = [0.140 + i * (w + gap) for i in range(4)]  # ends at 0.984
    h = 0.132

    # --- Row 1: Forward Test F3 ---
    y_f3 = 0.745
    ax.text(
        0.012,
        y_f3 + h * 0.62,
        "Forward Test F3",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=BLUE,
    )
    ax.text(
        0.012,
        y_f3 + h * 0.34,
        "(05–07 Jun 2020)",
        ha="left",
        va="center",
        fontsize=8.0,
        color=SLATE,
    )
    draw_box(
        ax,
        xs[0],
        y_f3,
        w,
        h,
        fc="#EBF4F9",
        ec=BLUE,
        title="1. FIT (10× subsample)",
        lines=["Start → F1 mid − 1 h", "394 / 56,651 rows"],
    )
    draw_box(
        ax,
        xs[1],
        y_f3,
        w,
        h,
        fc="#E7F6F3",
        ec=TEAL,
        title="2. CALIBRATION",
        lines=["F1 mid + 1 h → F1 + 3 d", "3,992 / 26,832 rows"],
    )
    draw_box(
        ax,
        xs[2],
        y_f3,
        w,
        h,
        fc="#FDF3E3",
        ec=AMBER,
        title="3. VALIDATION (F2)",
        lines=["F2 − 5 d → F2 end", "2,360 / 37,685 rows"],
    )
    draw_box(
        ax,
        xs[3],
        y_f3,
        w,
        h,
        fc="#FCECE7",
        ec=ORANGE,
        title="4. TEST WINDOW (F3)",
        lines=["F3 − 5 d → F3 end", "17,315 / 56,316 rows"],
    )
    mid_f3 = y_f3 + h / 2.0
    draw_arrow(ax, xs[0] + w + 0.005, xs[1] - 0.005, mid_f3, "2 h")
    draw_arrow(ax, xs[1] + w + 0.005, xs[2] - 0.005, mid_f3, "33 d")
    draw_arrow(ax, xs[2] + w + 0.005, xs[3] - 0.005, mid_f3, "28 h")

    # --- Row 2: Forward Test F4 ---
    y_f4 = 0.568
    ax.text(
        0.012,
        y_f4 + h * 0.62,
        "Forward Test F4",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=BLUE,
    )
    ax.text(
        0.012,
        y_f4 + h * 0.34,
        "(15 Jul 2020)",
        ha="left",
        va="center",
        fontsize=8.0,
        color=SLATE,
    )
    draw_box(
        ax,
        xs[0],
        y_f4,
        w,
        h,
        fc="#EBF4F9",
        ec=BLUE,
        title="1. FIT (10× subsample)",
        lines=["Start → F2 mid − 1 h", "948 / 84,156 rows"],
    )
    draw_box(
        ax,
        xs[1],
        y_f4,
        w,
        h,
        fc="#E7F6F3",
        ec=TEAL,
        title="2. CALIBRATION",
        lines=["F2 mid + 1 h → F3 − 5 d − 1 h", "817 / 9,163 rows (capped)"],
    )
    draw_box(
        ax,
        xs[2],
        y_f4,
        w,
        h,
        fc="#FDF3E3",
        ec=AMBER,
        title="3. VALIDATION (F3)",
        lines=["F3 − 5 d → F3 end", "17,315 / 56,316 rows"],
    )
    draw_box(
        ax,
        xs[3],
        y_f4,
        w,
        h,
        fc="#FCECE7",
        ec=ORANGE,
        title="4. TEST WINDOW (F4)",
        lines=["F4 − 5 d → F4 end", "1,622 / 30,873 rows"],
    )
    mid_f4 = y_f4 + h / 2.0
    draw_arrow(ax, xs[0] + w + 0.005, xs[1] - 0.005, mid_f4, "2 h")
    draw_arrow(ax, xs[1] + w + 0.005, xs[2] - 0.005, mid_f4, "1 h")
    draw_arrow(ax, xs[2] + w + 0.005, xs[3] - 0.005, mid_f4, "33 d")

    # Divider line
    ax.plot([0.012, 0.988], [0.518, 0.518], linestyle="--", color="#B8C7D1", linewidth=1.0)
    ax.text(
        0.50,
        0.488,
        "Frozen Pipeline & Paired Measurement–Decision Audit (Identical 10-Candidate Pool Across All 17 Splits)",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=NAVY,
    )

    # --- Row 3: 4 Pipeline Stages with clear 0.032 inter-box gaps ---
    pw = 0.219
    pgap = 0.032
    pxs = [0.014 + i * (pw + pgap) for i in range(4)]  # ends at 0.986
    ph = 0.210
    py = 0.242
    draw_box(
        ax,
        pxs[0],
        py,
        pw,
        ph,
        fc="#F2EFF8",
        ec=PURPLE,
        title="A. Fit Role (10 Candidates)",
        lines=[
            "5 Base: LR, RF, XGB, LGBM, CAT",
            "2 Regimes: Plain vs. Augmented",
            "(10% MCAR, 0.15$\\sigma_j$ noise, $\\pm 0.35\\sigma_j$)",
            "Training-only imputer & scaler",
        ],
    )
    draw_box(
        ax,
        pxs[1],
        py,
        pw,
        ph,
        fc="#E7F6F3",
        ec=TEAL,
        title="B. Calibration & Threshold",
        lines=[
            "Platt sigmoid ($C = 1000$) on Calib.",
            "Monotonicity guard: $a \\leq 0 \\rightarrow$ raw",
            "MCC-optimal threshold on Val.",
            "(199 fixed + 101 quantile grid)",
        ],
    )
    draw_box(
        ax,
        pxs[2],
        py,
        pw,
        ph,
        fc="#FDF3E3",
        ec=AMBER,
        title="C. Four Selection Policies",
        lines=[
            "PC / AC: max clean Val. MCC",
            "PM / AM: max-min Val. MCC over",
            "5 probes (clean, 0.15$\\sigma_j$ noise,",
            "$+0.5\\sigma_j, -0.5\\sigma_j$, 15% MCAR)",
        ],
    )
    draw_box(
        ax,
        pxs[3],
        py,
        pw,
        ph,
        fc="#F1F4F7",
        ec=SLATE,
        title="D. Shared Test Perturbations",
        lines=[
            "All artifacts FROZEN pre-test",
            "14 families / 90 settings (seed",
            "20260727): ±bias, noise, MCAR,",
            "outage, gain, blocks, ±$d_j$ (bar/°C/A)",
        ],
    )
    mid_p = py + ph / 2.0
    for i in range(3):
        draw_arrow(ax, pxs[i] + pw + 0.004, pxs[i + 1] - 0.004, mid_p)

    # --- Row 4: Paired Audit Summary Box ---
    bx, by, bw, bh = 0.014, 0.032, 0.972, 0.160
    summary_box = FancyBboxPatch(
        (bx, by),
        bw,
        bh,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor="#EAF2F8",
        edgecolor=BLUE,
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(summary_box)
    ax.text(
        0.50,
        by + bh * 0.67,
        r"Paired Audit Outputs (Per Split, Channel, Sign & Policy):   "
        r"$L = \mathrm{MCC}_{\mathrm{clean}} - \mathrm{MCC}_{\mathrm{deg}}$   |   "
        r"$R = \max_{m \in \mathcal{M}} \mathrm{MCC}(m) - \mathrm{MCC}(\mathrm{sel})$   |   "
        r"$\Delta\mathrm{ECE}$ & Brier",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=NAVY,
        zorder=3,
    )
    ax.text(
        0.50,
        by + bh * 0.27,
        "Secondary Comparators (4-Role Protocol):  Hydraulic Rig (2,205 cycles, 144 groups, 5 rotations)  •  "
        "AI4I 2020 (10,000 rows, 5 folds)  •  MetroPT-3 Balanced (59,445 rows, 5 folds)",
        ha="center",
        va="center",
        fontsize=6.9,
        color=SLATE,
        zorder=3,
    )

    out_pdf = out_dir / "fig_v4_chronological_protocol.pdf"
    out_png = out_dir / "fig_v4_chronological_protocol.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Generated: {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_figure(Path(__file__).resolve().parent)
