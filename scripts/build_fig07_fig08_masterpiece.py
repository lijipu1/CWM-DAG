#!/usr/bin/env python3
"""
Hand-crafted SCI publication-grade Figure 7 and Figure 8:
- Fig. 7: Clean 3-panel Efficiency-Safety Pareto Frontier (ALL 12 models on log-log axes,
  zero clumping/distortion) + matched horizontal bar charts of ICV-involved collisions
  and Harsh Brakes (a < -3.0 m/s^2) using verified Stage 13 canonical 46-scenario metrics.
- Fig. 8: Standalone 3000 veh/h, p = 100% peak-demand comparison cleanly split from the
  original bottom row with sequential (a)-(c) numbering:
  (a) Mean waiting time (s), (b) Mean time loss (s), (c) Rolling interweaving rate (%).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np

WT = Path("/media/abc/One Touch/ljp/cp-dag-stage13-worktree")
SRC = Path("/media/abc/One Touch/ljp/cp-dag-reciprocal-llm-20261125")
CAN = json.loads((WT / "stage13_evidence/canonical_smoothness_fuel.json").read_text())["methods"]
S12 = json.loads((SRC / "stage12_evidence/trc_stage12_master_results.json").read_text())

OUT_DIRS = [
    WT / "figures/trc_v9",
    Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch/trc_paper/figures_v9"),
]
ART_DIR = Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SOTA = [
    "NonCoop-Rule", "Signal-Control", "Max-Pressure", "VTL-Phase",
    "FCFS-AIM", "VP-DFST", "PPO", "MAPPO",
    "SAC", "DreamerV3-Actor", "CGC-Statutory", "CWM-DAG",
]

COLORS = {
    "NonCoop-Rule":    "#334155",
    "Signal-Control":  "#1D4ED8",
    "Max-Pressure":    "#0F766E",
    "VTL-Phase":       "#92400E",
    "FCFS-AIM":        "#6366F1",
    "VP-DFST":         "#0284C7",
    "PPO":             "#7C3AED",
    "MAPPO":           "#C2410C",
    "SAC":             "#4D7C0F",
    "DreamerV3-Actor": "#9D6B84",
    "CGC-Statutory":   "#64748B",
    "CWM-DAG":         "#B91C1C",
}

MARKERS = {
    "NonCoop-Rule":    "s",
    "Signal-Control":  "D",
    "Max-Pressure":    "^",
    "VTL-Phase":       "v",
    "FCFS-AIM":        ">",
    "VP-DFST":         "P",
    "PPO":             "X",
    "MAPPO":           "p",
    "SAC":             "<",
    "DreamerV3-Actor": "h",
    "CGC-Statutory":   "o",
    "CWM-DAG":         "*",
}

INCOMPLETE = {"VTL-Phase", "FCFS-AIM", "VP-DFST", "PPO", "DreamerV3-Actor"}


def style_ax(ax, grid_axis="y"):
    ax.tick_params(axis="both", direction="in", top=True, right=True, labelsize=9.2, colors="#000000")
    for sp in ax.spines.values():
        sp.set(color="#000000", linewidth=0.9)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#CBD5E1", ls=":", lw=0.65, zorder=0)


def build_fig07():
    fig = plt.figure(figsize=(9.4, 4.55))
    ax_p = fig.add_axes([0.072, 0.19, 0.405, 0.71])
    ax_c = fig.add_axes([0.618, 0.19, 0.155, 0.71])
    ax_h = fig.add_axes([0.798, 0.19, 0.188, 0.71])

    # ---- Panel (a): Log-log Pareto Frontier for ALL 12 models (zero clumping!) ----
    ax_p.set_xscale("log")
    ax_p.set_yscale("log")
    ax_p.set_xlim(2.6, 360.0)
    ax_p.set_ylim(38.0, 1250.0)

    # Subtle shaded region for gridlocked incomplete reservations (x > 60 s)
    ax_p.axvspan(60.0, 360.0, color="#F1F5F9", alpha=0.85, zorder=0)
    ax_p.axvline(60.0, color="#94A3B8", ls="--", lw=0.75, zorder=1)
    ax_p.text(148.0, 980.0, "Gridlocked\nincomplete*", ha="center", va="top",
              fontsize=8.6, style="italic", color="#000000", zorder=2)

    # Subtle highlight pointer around Pareto-optimal corner
    ax_p.annotate(
        "Pareto optimal\n(lower-left)", xy=(3.62, 60.5), xytext=(5.2, 47.0),
        ha="left", va="center", fontsize=8.2, style="italic", color="#000000",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.8), zorder=4,
    )

    # Plot all 12 points
    pts = {}
    for m in SOTA:
        x = float(CAN[m]["pooled_all_time_loss_s"])
        y = float(CAN[m]["sum_counts"]["any3_conflicts"])
        pts[m] = (x, y)
        sz = 135 if m == "CWM-DAG" else 42
        ec = "#000000" if m == "CWM-DAG" else "#1E293B"
        lw = 0.7 if m == "CWM-DAG" else 0.45
        ax_p.scatter([x], [y], c=COLORS[m], marker=MARKERS[m], s=sz,
                     edgecolors=ec, linewidths=lw, zorder=8 if m == "CWM-DAG" else 5)
    print("Fig. 7 Pareto coords:", {m: (round(v[0], 2), int(v[1])) for m, v in pts.items()})

    # Carefully verified non-overlapping label positions in data coordinates (log-log space)
    # (text_x, text_y, ha, va, use_arrow, display_label)
    label_specs = {
        "CWM-DAG":         (2.85, 108.0, "left",   "bottom", True,  "CWM-DAG\n(0 ICV col.)"),
        "NonCoop-Rule":    (19.5, 856.0, "left",   "center", False, "NonCoop-Rule"),
        "Signal-Control":  (15.2, 475.0, "center", "bottom", True,  "Signal-Control"),
        "Max-Pressure":    (3.05, 355.0, "left",   "center", True,  "Max-Pressure"),
        "CGC-Statutory":   (3.05, 232.0, "left",   "center", True,  "CGC-Statutory"),
        "SAC":             (13.8,  68.0, "left",   "top",    True,  "SAC"),
        "MAPPO":           (21.5, 108.0, "left",   "top",    True,  "MAPPO"),
        "DreamerV3-Actor": (20.5, 315.0, "left",   "bottom", True,  "DreamerV3*"),
        "PPO":             (33.0, 160.0, "left",   "center", True,  "PPO*"),
        "FCFS-AIM":        (110.0, 112.0, "center", "bottom", True,  "FCFS-AIM*"),
        "VTL-Phase":       (162.0, 45.0, "center", "top",    True,  "VTL-Phase*"),
        "VP-DFST":         (212.0,190.0, "center", "bottom", True,  "VP-DFST*"),
    }

    for m, (tx, ty, ha, va, arrow, disp) in label_specs.items():
        x, y = pts[m]
        weight = "bold" if m == "CWM-DAG" else "normal"
        fsize = 8.4 if m == "CWM-DAG" else 8.0
        if arrow:
            ax_p.annotate(
                disp, xy=(x, y), xytext=(tx, ty), ha=ha, va=va,
                fontsize=fsize, fontweight=weight, color="#000000",
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=1.5, shrinkB=4.2),
                zorder=9,
            )
        else:
            ax_p.text(tx, ty, disp, ha=ha, va=va, fontsize=fsize, fontweight=weight, color="#000000", zorder=9)

    ax_p.xaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 50, 100, 250]))
    ax_p.xaxis.set_major_formatter(FixedFormatter(["3", "5", "10", "20", "50", "100", "250"]))
    ax_p.yaxis.set_major_locator(FixedLocator([50, 100, 200, 400, 800]))
    ax_p.yaxis.set_major_formatter(FixedFormatter(["50", "100", "200", "400", "800"]))
    ax_p.xaxis.set_minor_locator(FixedLocator([]))
    ax_p.yaxis.set_minor_locator(FixedLocator([]))
    ax_p.set_xlabel("All-vehicle mean time loss (s, log scale)", fontsize=9.8, labelpad=4)
    ax_p.set_ylabel("Any-3 critical conflicts (log scale)", fontsize=9.8, labelpad=4)
    ax_p.set_title("(a) Efficiency–safety Pareto frontier", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    style_ax(ax_p, grid_axis="both")

    # ---- Panels (b) & (c): Clean matched horizontal bars (faithful to v8 layout!) ----
    y_pos = np.arange(len(SOTA))
    y_labels = [m + ("*" if m in INCOMPLETE else "") for m in SOTA]
    bar_colors = [COLORS[m] for m in SOTA]

    icv_cols = [int(CAN[m]["sum_counts"]["icv_collisions"]) for m in SOTA]
    harsh = [int(CAN[m]["sum_counts"]["harsh_brakes_lt_3_0"]) for m in SOTA]

    # (b) ICV-involved collisions
    ax_c.barh(y_pos, icv_cols, color=bar_colors, height=0.66, edgecolor="#1E293B", linewidth=0.35, zorder=3)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 74)
    ax_c.set_xticks([0, 20, 40, 60])
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(y_labels, fontsize=8.8)
    ax_c.set_xlabel("Count", fontsize=9.5, labelpad=4)
    ax_c.set_title("(b) ICV collisions", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    for yi, val in enumerate(icv_cols):
        weight = "bold" if SOTA[yi] == "CWM-DAG" else "normal"
        ax_c.text(val + 2.0, yi, f"{val}", va="center", ha="left", fontsize=8.4, fontweight=weight, color="#000000")
    style_ax(ax_c, grid_axis="x")
    ax_c.tick_params(axis="y", length=0)

    # (c) Harsh brakes (a < -3.0 m/s^2)
    ax_h.barh(y_pos, harsh, color=bar_colors, height=0.66, edgecolor="#1E293B", linewidth=0.35, zorder=3)
    ax_h.invert_yaxis()
    ax_h.set_xlim(0, 23200)
    ax_h.set_xticks([0, 5000, 10000, 15000])
    ax_h.set_xticklabels(["0", "5k", "10k", "15k"])
    ax_h.set_yticks(y_pos)
    ax_h.set_yticklabels([])
    ax_h.set_xlabel("Count (a < −3.0 m/s²)", fontsize=9.5, labelpad=4)
    ax_h.set_title("(c) Harsh brakes", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    for yi, val in enumerate(harsh):
        weight = "bold" if SOTA[yi] == "CWM-DAG" else "normal"
        ax_h.text(val + 460, yi, f"{val:,}", va="center", ha="left", fontsize=8.2, fontweight=weight, color="#000000")
    style_ax(ax_h, grid_axis="x")
    ax_h.tick_params(axis="y", length=0)

    fig.text(
        0.072, 0.025,
        "*Incomplete baselines retain full generated populations as right-censored delay lower bounds (46 canonical scenarios, 13,751 vehicles).",
        fontsize=8.6, color="#000000",
    )

    for d in OUT_DIRS:
        fig.savefig(d / "fig07_safety_and_rolling_interweaving.pdf", dpi=300)
        fig.savefig(d / "fig07_safety_and_rolling_interweaving.png", dpi=300)
    fig.savefig(ART_DIR / "fig07_safety_and_rolling_interweaving.png", dpi=300)
    plt.close(fig)
    print("Saved Fig. 7 successfully!")


def build_fig08():
    # Exact 3000 veh/h, p = 100% (seeds 42 & 73) numbers from Stage 12/13 frozen master results
    subset = {(3000, 1.0, 42), (3000, 1.0, 73)}
    methods = ["Max-Pressure", "PPO", "CWM-DAG"]
    xlabels = ["Max-Pressure", "PPO", "CWM-DAG"]

    def get_metrics(m):
        rows = [r for r in S12["scenarios"][m] if tuple(r["case"]) in subset]
        assert len(rows) == 2, f"Expected 2 rows for {m}, got {len(rows)}"
        n = sum(r["groups"]["All"]["n"] for r in rows)
        wait = sum(r["groups"]["All"]["waiting_time_sum"] for r in rows) / n
        tloss = sum(r["groups"]["All"]["time_loss_sum"] for r in rows) / n
        roll = 100.0 * sum(r["rolling_count"] for r in rows) / sum(r["rolling_denominator"] for r in rows)
        return wait, tloss, roll

    vals = {m: get_metrics(m) for m in methods}
    print("Fig. 8 verified 3000 veh/h p=100% values:", {k: tuple(round(v, 3) for v in vs) for k, vs in vals.items()})

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.65))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.16, top=0.77, wspace=0.35)
    fig.text(
        0.525, 0.94,
        "Peak arterial demand: 3000 veh/h · ICV penetration: 100% (mean of seeds 42 and 73)",
        ha="center", va="top", fontsize=10.2, color="#000000",
    )

    specs = [
        (0, "(a) Mean waiting time", "Mean waiting time (s)", "{:.2f}", 42.0, [0, 10, 20, 30, 40]),
        (1, "(b) Mean time loss", "Mean time loss (s)", "{:.2f}", 52.0, [0, 10, 20, 30, 40, 50]),
        (2, "(c) Rolling interweaving rate", "Rolling interweaving rate (%)", "{:.1f}%", 82.0, [0, 20, 40, 60, 80]),
    ]
    bar_colors = [COLORS[m] for m in methods]
    x = np.arange(len(methods))

    for idx, title, ylabel, fmt, ymax, yticks in specs:
        ax = axes[idx]
        ys = [vals[m][idx] for m in methods]
        bars = ax.bar(x, ys, width=0.54, color=bar_colors, edgecolor="#0F172A", linewidth=0.55, zorder=3)
        ax.set_xlim(-0.56, 2.56)
        ax.set_ylim(0, ymax)
        ax.set_yticks(yticks)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.3)
        ax.set_ylabel(ylabel, fontsize=9.8, labelpad=4)
        ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", pad=8)
        for bi, (bar, val) in enumerate(zip(bars, ys)):
            weight = "bold" if methods[bi] == "CWM-DAG" else "normal"
            y_txt = val + ymax * 0.028
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, y_txt,
                fmt.format(val), ha="center", va="bottom",
                fontsize=9.6, fontweight=weight, color="#000000", zorder=5,
            )
        style_ax(ax, grid_axis="y")
        ax.tick_params(axis="x", pad=5)

    for d in OUT_DIRS:
        fig.savefig(d / "fig08_peak_3000_subset_comparison.pdf", dpi=300)
        fig.savefig(d / "fig08_peak_3000_subset_comparison.png", dpi=300)
    fig.savefig(ART_DIR / "fig08_peak_3000_subset_comparison.png", dpi=300)
    plt.close(fig)
    print("Saved Fig. 8 successfully!")


if __name__ == "__main__":
    build_fig07()
    build_fig08()
