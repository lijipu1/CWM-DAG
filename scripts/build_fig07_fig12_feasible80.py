#!/usr/bin/env python3
"""
Hand-crafted SCI publication-grade Figure 7 and Figure 12 updated to the COMPLETE
40-cell (80-scenario: Zone I + Zone III, 21,827 vehicles: 14,759 ICVs, 7,068 HDVs)
feasible-domain master results (stage13_evidence/feasible80_master_results.json).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

WT = Path("/media/abc/One Touch/ljp/cp-dag-stage13-worktree")
F80 = json.loads((WT / "stage13_evidence/feasible80_master_results.json").read_text())
M = F80["methods"]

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

INCOMPLETE = {m for m in SOTA if M[m]["incomplete_episodes"] > 0}


def style_ax(ax, grid_axis="y"):
    ax.tick_params(axis="both", direction="in", top=True, right=True, labelsize=9.2, colors="#000000")
    for sp in ax.spines.values():
        sp.set(color="#000000", linewidth=0.9)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#CBD5E1", ls=":", lw=0.65, zorder=0)
    else:
        ax.grid(False)


def build_fig07():
    fig = plt.figure(figsize=(9.4, 4.65))
    ax_p = fig.add_axes([0.078, 0.19, 0.402, 0.71])
    ax_c = fig.add_axes([0.622, 0.19, 0.152, 0.71])
    ax_h = fig.add_axes([0.798, 0.19, 0.188, 0.71])

    # ---- Panel (a): Log-log Pareto Frontier for ALL 12 models (80 scenarios!) ----
    ax_p.set_xscale("log")
    ax_p.set_yscale("log")
    ax_p.set_xlim(3.1, 290.0)
    ax_p.set_ylim(125.0, 2100.0)

    # Shaded region for gridlocked incomplete reservation baselines (x > 45 s)
    ax_p.axvspan(45.0, 290.0, color="#F1F5F9", alpha=0.85, zorder=0)
    ax_p.axvline(45.0, color="#94A3B8", ls="--", lw=0.75, zorder=1)
    ax_p.text(115.0, 1750.0, "Gridlocked\nincomplete*", ha="center", va="top",
              fontsize=8.6, style="italic", color="#000000", zorder=2)

    pts = {}
    for m in SOTA:
        x = float(M[m]["all_time_loss_s"])
        y = float(M[m]["sum_counts"]["any3"])
        pts[m] = (x, y)
        sz = 140 if m == "CWM-DAG" else 42
        ec = "#000000" if m == "CWM-DAG" else "#1E293B"
        lw = 0.7 if m == "CWM-DAG" else 0.45
        ax_p.scatter([x], [y], c=COLORS[m], marker=MARKERS[m], s=sz,
                     edgecolors=ec, linewidths=lw, zorder=8 if m == "CWM-DAG" else 5)

    # Carefully verified non-overlapping label positions in log-log space
    label_specs = {
        "CWM-DAG":         (3.22,  465.0, "left",   "bottom", True,  "CWM-DAG\n(0 ICV col.)"),
        "NonCoop-Rule":    (14.5, 1317.0, "left",   "center", False, "NonCoop-Rule"),
        "CGC-Statutory":   (3.35, 1015.0, "left",   "bottom", True,  "CGC-Statutory"),
        "SAC":             (5.50,  218.0, "center", "top",    True,  "SAC"),
        "Max-Pressure":    (11.6,  168.0, "center", "top",    True,  "Max-Pressure"),
        "Signal-Control":  (21.0,  238.0, "left",   "top",    True,  "Signal-Control"),
        "MAPPO":           (12.2,  765.0, "center", "bottom", True,  "MAPPO*"),
        "DreamerV3-Actor": (17.0,  960.0, "left",   "bottom", True,  "DreamerV3*"),
        "PPO":             (23.5,  485.0, "left",   "center", True,  "PPO*"),
        "FCFS-AIM":        (76.0,  540.0, "center", "bottom", True,  "FCFS-AIM*"),
        "VP-DFST":         (170.0, 620.0, "center", "bottom", True,  "VP-DFST*"),
        "VTL-Phase":       (150.0, 145.0, "center", "top",    True,  "VTL-Phase*"),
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

    ax_p.xaxis.set_major_locator(FixedLocator([4, 7, 10, 20, 50, 100, 200]))
    ax_p.xaxis.set_major_formatter(FixedFormatter(["4", "7", "10", "20", "50", "100", "200"]))
    ax_p.yaxis.set_major_locator(FixedLocator([150, 300, 600, 1200]))
    ax_p.yaxis.set_major_formatter(FixedFormatter(["150", "300", "600", "1200"]))
    ax_p.xaxis.set_minor_locator(FixedLocator([]))
    ax_p.yaxis.set_minor_locator(FixedLocator([]))
    ax_p.set_xlabel("All-vehicle mean time loss (s, log scale)", fontsize=9.8, labelpad=4)
    ax_p.set_ylabel("Any-3 critical conflicts (log scale)", fontsize=9.8, labelpad=4)
    ax_p.set_title("(a) Efficiency–safety Pareto frontier", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    style_ax(ax_p, grid_axis="both")

    # ---- Panels (b) & (c): Matched horizontal bars across all 80 scenarios ----
    y_pos = np.arange(len(SOTA))
    y_labels = [m + ("*" if m in INCOMPLETE else "") for m in SOTA]
    bar_colors = [COLORS[m] for m in SOTA]

    icv_cols = [int(M[m]["sum_counts"]["icv_collisions"]) for m in SOTA]
    harsh = [int(M[m]["sum_counts"]["harsh_brakes_lt_3_0"]) for m in SOTA]

    # (b) ICV-involved collisions
    ax_c.barh(y_pos, icv_cols, color=bar_colors, height=0.66, edgecolor="#1E293B", linewidth=0.35, zorder=3)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 98)
    ax_c.set_xticks([0, 25, 50, 75])
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(y_labels, fontsize=8.7)
    ax_c.set_xlabel("Count", fontsize=9.5, labelpad=4)
    ax_c.set_title("(b) ICV collisions", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    for yi, val in enumerate(icv_cols):
        weight = "bold" if SOTA[yi] == "CWM-DAG" else "normal"
        ax_c.text(val + 2.5, yi, f"{val}", va="center", ha="left", fontsize=8.4, fontweight=weight, color="#000000")
    style_ax(ax_c, grid_axis="x")
    ax_c.tick_params(axis="y", length=0)

    # (c) Harsh brakes (a < -3.0 m/s^2)
    ax_h.barh(y_pos, harsh, color=bar_colors, height=0.66, edgecolor="#1E293B", linewidth=0.35, zorder=3)
    ax_h.invert_yaxis()
    ax_h.set_xlim(0, 48000)
    ax_h.set_xticks([0, 10000, 20000, 30000])
    ax_h.set_xticklabels(["0", "10k", "20k", "30k"])
    ax_h.set_yticks(y_pos)
    ax_h.set_yticklabels([])
    ax_h.set_xlabel("Count (a < −3.0 m/s²)", fontsize=9.5, labelpad=4)
    ax_h.set_title("(c) Harsh brakes", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    for yi, val in enumerate(harsh):
        weight = "bold" if SOTA[yi] == "CWM-DAG" else "normal"
        ax_h.text(val + 900, yi, f"{val:,}", va="center", ha="left", fontsize=8.2, fontweight=weight, color="#000000")
    style_ax(ax_h, grid_axis="x")
    ax_h.tick_params(axis="y", length=0)

    fig.text(
        0.078, 0.025,
        "*Incomplete baselines retain full generated populations as right-censored delay lower bounds (40 feasible cells, 80 scenarios, 21,827 vehicles).",
        fontsize=8.5, color="#000000",
    )

    for d in OUT_DIRS:
        fig.savefig(d / "fig07_safety_and_rolling_interweaving.pdf", dpi=300)
        fig.savefig(d / "fig07_safety_and_rolling_interweaving.png", dpi=300)
    fig.savefig(ART_DIR / "fig07_safety_and_rolling_interweaving.png", dpi=300)
    plt.close(fig)
    print("Saved 80-scenario Fig. 7 successfully!")


def build_fig12():
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.55))
    fig.subplots_adjust(left=0.078, right=0.985, bottom=0.29, top=0.78, wspace=0.42)

    methods = ("NonCoop-Rule", "Signal-Control", "Max-Pressure", "PPO", "CWM-DAG")
    short = ["Native", "Signal", "Max-P", "PPO*", "CWM-DAG"]
    x = np.arange(len(methods))

    # (a) HDV externality (mean HDV time loss across 7,068 HDVs)
    hdv_vals = [M[m]["hdv_time_loss_s"] for m in methods]
    bars = axes[0].bar(x, hdv_vals, width=0.62, color=[COLORS[m] for m in methods], edgecolor="#0F172A", lw=0.45, zorder=3)
    axes[0].set_ylim(0, 17.5)
    axes[0].set_yticks([0, 5, 10, 15])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=52, ha="right", fontsize=9.4)
    axes[0].set_ylabel("HDV mean time loss (s)", fontsize=9.8)
    axes[0].set_title("(a) HDV externality", loc="left", fontsize=10.8, fontweight="bold", pad=8)
    for bi, (bar, val) in enumerate(zip(bars, hdv_vals)):
        w = "bold" if methods[bi] == "CWM-DAG" else "normal"
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, val + 0.45, f"{val:.2f}",
                     ha="center", va="bottom", fontsize=8.4, fontweight=w, color="#000000", zorder=5)
    style_ax(axes[0], grid_axis="y")

    # (b) Safety indicators (TTC, PET, DRAC across 80 scenarios)
    ssm_colors = ("#94A3B8", "#4D7C8A", "#0F766E")
    ssm_keys = ("ttc", "pet", "drac")
    for j, (key, col) in enumerate(zip(ssm_keys, ssm_colors)):
        vals = [M[m]["sum_counts"][key] for m in methods]
        axes[1].bar(x + (j - 1) * 0.25, vals, width=0.23, color=col, edgecolor="#0F172A", lw=0.35, zorder=3)
    axes[1].set_ylim(0, 1220)
    axes[1].set_yticks([0, 300, 600, 900, 1200])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, rotation=52, ha="right", fontsize=9.4)
    axes[1].set_ylabel("Critical encounters (80 ep.)", fontsize=9.8)
    axes[1].set_title("(b) Safety indicators", loc="left", fontsize=10.8, fontweight="bold", pad=8)
    style_ax(axes[1], grid_axis="y")

    # (c) Observed single-ICV time loss empirical CDF (14,759 ICVs)
    for m in methods:
        cdf = F80["icv_tl_cdf"][m]
        axes[2].plot(
            cdf["x"], cdf["y"], color=COLORS[m],
            lw=2.1 if m == "CWM-DAG" else 1.35,
            zorder=6 if m == "CWM-DAG" else 4,
        )
    axes[2].set_xlim(-15, 760)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xticks([0, 250, 500, 750])
    axes[2].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[2].set_xlabel("ICV time loss (s)", fontsize=9.8)
    axes[2].set_ylabel("Empirical CDF", fontsize=9.8)
    axes[2].set_title("(c) Observed ICV tail", loc="left", fontsize=10.8, fontweight="bold", pad=8)
    style_ax(axes[2], grid_axis="both")

    # Unified top legend
    leg_handles = [
        Line2D([], [], color=COLORS[m], marker=MARKERS[m], lw=1.6, ms=4.5, label=m + ("*" if m in INCOMPLETE else ""))
        for m in methods
    ] + [
        Patch(facecolor=col, edgecolor="#0F172A", lw=0.4, label=lbl)
        for col, lbl in zip(ssm_colors, ("TTC < 1.5 s", "PET < 1.0 s", "DRAC > 3.0 m/s²"))
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=4, frameon=False, fontsize=9.4, columnspacing=1.1, handlelength=1.5,
    )
    fig.text(
        0.078, 0.052,
        "Full feasible domain (40 cells, 80 scenarios: 14,759 ICVs, 7,068 HDVs). *PPO retains unfinished trips as lower bounds.",
        fontsize=8.5, color="#000000",
    )
    fig.text(
        0.078, 0.016,
        "CWM-DAG keeps HDV externality minimal (5.45 s vs. 14.22 s Signal / 10.83 s Max-P) with the tightest ICV P95 tail (15.83 s).",
        fontsize=8.5, color="#000000",
    )

    for d in OUT_DIRS:
        fig.savefig(d / "fig12_hdv_externality_and_tail_cdf.pdf", dpi=300)
        fig.savefig(d / "fig12_hdv_externality_and_tail_cdf.png", dpi=300)
    fig.savefig(ART_DIR / "fig12_hdv_externality_and_tail_cdf.png", dpi=300)
    plt.close(fig)
    print("Saved 80-scenario Fig. 12 successfully!")


if __name__ == "__main__":
    build_fig07()
    build_fig12()
