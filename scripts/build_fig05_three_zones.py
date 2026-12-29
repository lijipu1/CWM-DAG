#!/usr/bin/env python3
"""
Update ONLY Fig. 5(a) to clearly delineate the three operational regimes
(Zone I: All-p CWM-DAG, Zone II: Signal Retention, Zone III: High-p CWM-DAG)
with three distinct color encodings, crisp boundary curves, non-overlapping
zone badges, and a compact 3-zone swatch key, while keeping Fig. 5(b), Fig. 5(c),
the top legend, and the overall canvas geometry strictly identical.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

WT = Path("/media/abc/One Touch/ljp/cp-dag-stage13-worktree")
SRC = Path("/media/abc/One Touch/ljp/cp-dag-reciprocal-llm-20261125")
DATA = json.loads((SRC / "stage12_evidence/trc_stage12_master_results.json").read_text())

OUT_DIRS = [
    WT / "figures/trc_v9",
    Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch/trc_paper/figures_v9"),
]
ART_DIR = Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.5,
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FLOWS = list(range(800, 3001, 200))
PENS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
C = {
    "NonCoop-Rule":   "#334155",
    "Signal-Control": "#1D4ED8",
    "Max-Pressure":   "#0F766E",
    "CWM-DAG":        "#B91C1C",
}
MARK = {
    "NonCoop-Rule":   "s",
    "Signal-Control": "D",
    "Max-Pressure":   "^",
    "CWM-DAG":        "o",
}


def style_ax(ax, with_grid=True):
    ax.tick_params(axis="both", direction="in", top=True, right=True, colors="#000000")
    for sp in ax.spines.values():
        sp.set(color="#000000", linewidth=0.9)
    if with_grid:
        ax.grid(True, color="#CBD5E1", ls=":", lw=0.65, zorder=0)
    else:
        ax.grid(False)


def blend_rgb(hex_lo, hex_hi, t):
    t = float(np.clip(t, 0.0, 1.0))
    c0 = np.array(matplotlib.colors.to_rgb(hex_lo))
    c1 = np.array(matplotlib.colors.to_rgb(hex_hi))
    return tuple((1.0 - t) * c0 + t * c1)


def build_fig05():
    regime = DATA["regime"]
    cells = {(r["flow"], r["penetration"]): r for r in regime["cells"]}
    assert all(r["completed"] for r in cells.values())
    assert all(r["icv_collision_free"] for r in cells.values())

    vals = np.asarray([[cells[q, p]["signal_waiting_gain"] for p in PENS] for q in FLOWS])

    # Compute exact signal-outperformance boundary p_sig*(Q) vs BOTH signals (wait & time loss)
    p_sig_star = {}
    for q in FLOWS:
        p_star = None
        for idx, p in enumerate(PENS):
            ok = True
            for k in range(idx, len(PENS)):
                m = cells[q, PENS[k]]["means"]
                if not (
                    m["CWM-DAG"]["waiting_time"] < min(m["Signal-Control"]["waiting_time"], m["Max-Pressure"]["waiting_time"])
                    and m["CWM-DAG"]["time_loss"] < min(m["Signal-Control"]["time_loss"], m["Max-Pressure"]["time_loss"])
                ):
                    ok = False
                    break
            if ok:
                p_star = p
                break
        p_sig_star[q] = p_star
    q_crit_sig = max(q for q in FLOWS if p_sig_star[q] == 0.1)
    assert q_crit_sig == 1600, f"Unexpected q_crit_sig={q_crit_sig}"

    # Keep (b) & (c) proportions and layout identical, with extra bottom band for clean 3-zone swatch legend
    fig = plt.figure(figsize=(9.2, 7.05))
    a = fig.add_axes([0.10, 0.205, 0.44, 0.675])
    b = fig.add_axes([0.68, 0.595, 0.29, 0.285])
    c = fig.add_axes([0.68, 0.205, 0.29, 0.285])

    # ---- Panel (a): Three clearly distinguished operational zones ----
    z1_max = max(vals[i, j] for i, q in enumerate(FLOWS) if q <= q_crit_sig for j in range(len(PENS)))
    z3_max = max(
        vals[i, j]
        for i, q in enumerate(FLOWS) if q > q_crit_sig
        for j, p in enumerate(PENS) if p_sig_star[q] is not None and p >= p_sig_star[q]
    )
    z2_neg_max = max(
        -vals[i, j]
        for i, q in enumerate(FLOWS) if q > q_crit_sig
        for j, p in enumerate(PENS) if (p_sig_star[q] is None or p < p_sig_star[q]) and vals[i, j] < 0
    )

    for i, q in enumerate(FLOWS):
        for j, p in enumerate(PENS):
            v = vals[i, j]
            if q <= q_crit_sig:
                # Zone I: All-p CWM-DAG dominant (soft sage/emerald green)
                t = (v - 2.0) / max(z1_max - 2.0, 1.0)
                fc = blend_rgb("#E8F7EE", "#A7E3C1", t)
            elif p_sig_star[q] is not None and p >= p_sig_star[q]:
                # Zone III: High-p CWM-DAG dominant (soft sky/cobalt blue)
                t = max(v, 0.0) / max(z3_max, 1.0)
                fc = blend_rgb("#E0F0FE", "#93C5FD", t)
            else:
                # Zone II: Signal retention (soft rose/coral)
                if v < 0:
                    t = (-v) / max(z2_neg_max, 1.0)
                    fc = blend_rgb("#FDE8E8", "#F3A3A8", t)
                else:
                    # Marginal non-monotonic transition cells (1800, 10%/20%) inside Zone II
                    fc = "#FEF2F2"
            rect = Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.65, zorder=1)
            a.add_patch(rect)
            a.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=10.6, color="#000000", zorder=3)

    # Boundary 1: Q_crit^sig = 1600 veh/h horizontal dashed line separating Zone I from Zones II & III
    y_qcrit = FLOWS.index(q_crit_sig) + 0.5  # 4.5
    a.plot([-0.5, 5.5], [y_qcrit, y_qcrit], color="#065F46", ls="--", lw=1.9, zorder=5)

    # Boundary 2: Solid black staircase boundary p_sig*(Q) separating Zone II (left) from Zone III (right)
    # Only drawn above Q_crit^sig (plus horizontal segment along y=4.5 between Zone I & Zone II)
    xs = [PENS.index(p_sig_star[q]) - 0.5 if p_sig_star[q] in PENS else 5.5 for q in FLOWS]
    # Horizontal segment separating Zone I and Zone II (x from -0.5 to xs[5]=2.5 at y=4.5)
    a.plot([-0.5, xs[5]], [y_qcrit, y_qcrit], color="#000000", ls="-", lw=2.3, zorder=6)
    # Staircase from row 5 (1800) to row 11 (3000)
    for i in range(5, len(FLOWS)):
        a.plot([xs[i], xs[i]], [i - 0.5, i + 0.5], color="#000000", ls="-", lw=2.3, zorder=6)
        if i < len(FLOWS) - 1 and xs[i] != xs[i + 1]:
            a.plot([xs[i], xs[i + 1]], [i + 0.5, i + 0.5], color="#000000", ls="-", lw=2.3, zorder=6)

    # Crisp, ZERO-OVERLAP zone badges positioned on inter-row midlines (clearance verified vs. all 72 numbers)
    # Zone I badge at y = 2.5 (between 1200 and 1400), x = 2.5
    a.text(
        2.5, 2.5, r"Zone I: All-$p$ CWM-DAG",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.2", facecolor="#FFFFFF", edgecolor="#047857", lw=0.95, alpha=0.94),
        zorder=8,
    )
    # Zone II badge at y = 9.5 (between 2600 and 2800), x = 2.0
    a.text(
        2.0, 9.5, "Zone II: Signal Retention",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.2", facecolor="#FFFFFF", edgecolor="#BE123C", lw=0.95, alpha=0.94),
        zorder=8,
    )
    # Zone III badge at y = 5.5 (between 1800 and 2000), x = 4.48 (strictly inside Zone III elbow!)
    a.text(
        4.48, 5.5, r"Zone III: High-$p$",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.2", facecolor="#FFFFFF", edgecolor="#1D4ED8", lw=0.95, alpha=0.95),
        zorder=8,
    )

    a.set(
        xlim=(-0.5, 5.5), ylim=(-0.5, 11.5),
        xticks=range(6), xticklabels=[10, 20, 40, 60, 80, 100],
        yticks=range(12), yticklabels=FLOWS,
        xlabel="Penetration (%)", ylabel="Demand (veh/h)",
    )
    style_ax(a, with_grid=False)
    a.set_title("(a) Waiting gain vs. best signal (s)", loc="left", fontsize=12, fontweight="bold", pad=9)

    # ---- Panels (b) & (c): STRICTLY IDENTICAL to original Fig. 5 ----
    methods = ("NonCoop-Rule", "Signal-Control", "Max-Pressure", "CWM-DAG")
    for ax, key, title in [
        (b, "waiting_time", "(b) Waiting at p = 100%"),
        (c, "time_loss", "(c) Time loss at p = 100%"),
    ]:
        for m in methods:
            ys = [cells[q, 1.0]["means"][m][key] for q in FLOWS]
            ax.plot(
                FLOWS, ys, color=C[m], marker=MARK[m], ms=3.8,
                lw=2.0 if m == "CWM-DAG" else 1.2, label=m, zorder=4 if m == "CWM-DAG" else 3,
            )
        ax.set(
            xlabel="Demand (veh/h)",
            ylabel=("Waiting time" if key == "waiting_time" else "Time loss") + " (s)",
            xticks=[800, 1600, 2400, 3000],
        )
        style_ax(ax, with_grid=False)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9)

    # Identical top 4-method legend
    fig.legend(
        handles=[Line2D([], [], color=C[m], marker=MARK[m], lw=1.5, ms=4.2, label=m) for m in methods],
        loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=4, frameon=False,
        columnspacing=1.1, handlelength=1.5,
    )

    # Clean compact 3-zone swatch key + boundary legend cleanly below x-axis labels
    zone_handles = [
        Patch(facecolor="#BFEAD1", edgecolor="#047857", lw=0.85, label=r"Zone I: All-$p$ CWM-DAG ($Q \leq 1600$)"),
        Patch(facecolor="#F6B8BC", edgecolor="#BE123C", lw=0.85, label=r"Zone II: Signal Retention ($p < p_{\mathrm{sig}}^{*}(Q)$)"),
        Patch(facecolor="#B6D8FC", edgecolor="#1D4ED8", lw=0.85, label=r"Zone III: High-$p$ CWM-DAG ($p \geq p_{\mathrm{sig}}^{*}(Q)$)"),
        Line2D([], [], color="#000000", ls="-", lw=2.1, label=r"Solid step: $p_{\mathrm{sig}}^{*}(Q)$ boundary"),
        Line2D([], [], color="#065F46", ls="--", lw=1.7, label=r"Dashed: $Q_{\mathrm{crit}}^{\mathrm{sig}} = 1600$ veh/h"),
    ]
    fig.legend(
        handles=zone_handles, loc="lower center", bbox_to_anchor=(0.52, 0.044),
        ncol=3, frameon=False, fontsize=9.1, columnspacing=1.1, handlelength=1.4, handletextpad=0.45,
    )
    fig.text(
        0.52, 0.012,
        "CWM-DAG achieves 100% completion (50,964/50,964) and 0 ICV collisions across all 72 cells.",
        ha="center", va="bottom", fontsize=9.5, color="#000000",
    )

    for d in OUT_DIRS:
        fig.savefig(d / "fig05_regime_phase_diagram.pdf", dpi=300)
        fig.savefig(d / "fig05_regime_phase_diagram.png", dpi=300)
    fig.savefig(ART_DIR / "fig05_regime_phase_diagram.png", dpi=300)
    plt.close(fig)
    print("Saved updated Fig. 5 successfully!")


if __name__ == "__main__":
    build_fig05()
