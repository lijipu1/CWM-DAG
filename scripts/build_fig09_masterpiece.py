#!/usr/bin/env python3
"""
Hand-crafted publication-grade Figure 9 for Transportation Research Part C:
4-row x 4-timestep (t1..t4) microscopic spatiotemporal evolution at 3000 veh/h, p=100% (seed 73)
explicitly contrasting the 3 baseline structural failure classes (Section 5.2.2) against CWM-DAG,
paired with 3 synchronized bottom telemetry curves (including Max-Pressure signal reference).
100% real SUMO trajectories and geometry-verified chongqing_full.net.xml polygons.
"""
import csv
import gzip
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon
import numpy as np
from shapely.geometry import LineString, Polygon as GeometryPolygon, box
from shapely.ops import unary_union

WT = Path("/media/abc/One Touch/ljp/cp-dag-stage13-worktree")
sys.path.insert(0, str(WT))
from scripts.stage12_figure_geometry import footprint, heading as vehicle_heading, lane_tangent, network

TRAJ_ROOT = WT / "outputs/stage13_trc/canonical/f3000_p1_s73"
OUT_PNG = WT / "figures/trc_v9/fig09_qualitative_control_showcase.png"
OUT_PDF = WT / "figures/trc_v9/fig09_qualitative_control_showcase.pdf"
SCRATCH_PNG = Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch/trc_paper/figures_v9/fig09_qualitative_control_showcase.png")
SCRATCH_PDF = Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch/trc_paper/figures_v9/fig09_qualitative_control_showcase.pdf")
ART_PNG = Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/fig09_qualitative_control_showcase.png")
STATS_JSON = Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch/fig09_verified_telemetry.json")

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

T0, T1 = 556.0, 562.0
KEY_TIMES = [556.0, 558.0, 560.0, 562.0]
XMIN, XMAX = -44.0, 44.0
YMIN, YMAX = -38.0, 38.0
STOP_THRESH = 1.5  # m/s

FILM_METHODS = [
    ("VP-DFST", "(a) Type 1 — VP-DFST (1D serialization gridlock)"),
    ("CGC-Statutory", "(b) Type 2 — CGC-Statutory (passive statutory queuing)"),
    ("PPO", "(c) Type 3 — PPO (RL safety-shield stalling)"),
    ("CWM-DAG", "(d) CWM-DAG (Ours — continuous rolling interweaving)"),
]

CURVE_STYLE = {
    "VP-DFST":       dict(color="#0284C7", ls="-",  lw=1.35, label="VP-DFST (Type 1)"),
    "CGC-Statutory": dict(color="#475569", ls="-.", lw=1.35, label="CGC-Statutory (Type 2)"),
    "PPO":           dict(color="#7C3AED", ls="-",  lw=1.35, label="PPO (Type 3)"),
    "Max-Pressure":  dict(color="#0F766E", ls="--", lw=1.45, label="Max-Pressure (Signal ref.)"),
    "CWM-DAG":       dict(color="#B91C1C", ls="-",  lw=2.10, label="CWM-DAG (Ours)"),
}


def load_window(method, center):
    p = TRAJ_ROOT / method / "pair/controlled/vehicle_trajectory.csv.gz"
    tracks = {}
    by_t = {}
    with gzip.open(p, "rt") as f:
        for r in csv.DictReader(f):
            t = round(float(r["simulation_time"]), 1)
            if T0 - 2.6 <= t <= T1 + 0.2:
                tracks.setdefault(r["vehicle_id"], []).append(r)
                if T0 <= t <= T1:
                    x = float(r["x"]) - center[0]
                    y = float(r["y"]) - center[1]
                    if XMIN <= x <= XMAX and YMIN <= y <= YMAX:
                        by_t.setdefault(t, []).append(r)
    return tracks, by_t


def build_pavement(net, center):
    crop = box(XMIN - 12, YMIN - 12, XMAX + 12, YMAX + 12)
    parts = [net["pavement"]]
    for j in ET.parse(WT / "data/sumo/chongqing_full.net.xml").getroot().findall("junction"):
        if not j.get("shape"):
            continue
        pts = np.array([list(map(float, pt.split(",")[:2])) for pt in j.get("shape").split()]) - center
        poly = GeometryPolygon(pts)
        if poly.is_valid and poly.intersects(crop):
            parts.append(poly)
    for lane in net["lanes"].values():
        ln = LineString(lane["points"] - center)
        if ln.intersects(crop):
            parts.append(ln.buffer(lane["width"] / 2.0, cap_style=2, join_style=2))
    return unary_union(parts)


def draw_road(ax, net, pavement, center):
    ax.set_facecolor("#F1F5F9")
    geoms = [pavement] if pavement.geom_type == "Polygon" else list(pavement.geoms)
    for poly in geoms:
        ax.add_patch(Polygon(np.asarray(poly.exterior.coords), fc="#2D3748", ec="#64748B", lw=0.55, zorder=1))

    # Group lanes by edge for verified white dashed dividers & amber centerlines
    groups = {}
    for lane in net["nearby"]:
        groups.setdefault(lane["edge"], []).append(lane)
    for lanes in groups.values():
        lanes = sorted(lanes, key=lambda l: int(l["id"].rsplit("_", 1)[1]))
        for lane in lanes[:-1]:
            ln = LineString(lane["points"] - center).parallel_offset(lane["width"] / 2.0, "left", join_style=2)
            for seg in ([ln] if ln.geom_type == "LineString" else ln.geoms):
                xy = np.asarray(seg.coords)
                ax.plot(xy[:, 0], xy[:, 1], color="#E2E8F0", lw=0.55, ls=(0, (3.5, 2.8)), zorder=3)
        lane = lanes[-1]
        ln = LineString(lane["points"] - center).parallel_offset(lane["width"] / 2.0, "left", join_style=2)
        if ln.geom_type == "LineString":
            xy = np.asarray(ln.coords)
            ax.plot(xy[:, 0], xy[:, 1], color="#F59E0B", lw=0.75, zorder=3)

    # Verified stop lines
    for stop in net["stop_lines"]:
        xy = stop["points"]
        ax.plot(xy[:, 0], xy[:, 1], color="#FFFFFF", lw=1.15, zorder=4)

    # Subtle verified approach direction arrows
    inner_box = box(XMIN + 4, YMIN + 4, XMAX - 4, YMAX - 4)
    for lane in net["nearby"]:
        if lane["length"] < 35 or lane["id"].startswith(":"):
            continue
        pts = lane["points"] - center
        if np.linalg.norm(pts[-1]) >= np.linalg.norm(pts[0]):
            continue
        ln = LineString(pts)
        along = max(0.0, ln.length - 12.0)
        pt = ln.interpolate(along)
        if not inner_box.contains(pt):
            continue
        d = lane_tangent(lane, lane["length"] * along / max(1e-6, ln.length))
        ax.annotate(
            "",
            xy=(pt.x + 2.8 * d[0], pt.y + 2.8 * d[1]),
            xytext=(pt.x - 1.6 * d[0], pt.y - 1.6 * d[1]),
            arrowprops=dict(arrowstyle="->", color="#CBD5E1", lw=0.55, mutation_scale=5.5),
            zorder=4,
        )

    # Core junction dashed conflict-zone ring
    bxy = np.asarray(net["junction"].exterior.coords)
    ax.plot(bxy[:, 0], bxy[:, 1], color="#F59E0B", lw=0.7, ls="--", alpha=0.85, zorder=4)


def draw_frame(ax, net, pavement, center, frame_rows, tracks, frame_time, show_scale=False):
    draw_road(ax, net, pavement, center)
    moving_cnt = 0
    stopped_cnt = 0
    for r in frame_rows:
        spd = float(r["speed"])
        moving = spd > STOP_THRESH
        if moving:
            moving_cnt += 1
        else:
            stopped_cnt += 1
        trk = tracks[r["vehicle_id"]]
        direction, _ = vehicle_heading(r, trk, net)
        front = np.array([float(r["x"]), float(r["y"])]) - center
        body, _ = footprint(front, direction, 5.0, 1.8)
        assert pavement.buffer(0.8).covers(body), f"Off-pavement vehicle {r['vehicle_id']}"

        vcolor = "#0EA5E9" if moving else "#DC2626"
        if moving:
            trail = [q for q in trk if frame_time - 2.4 <= float(q["simulation_time"]) <= frame_time]
            for j, (a, b) in enumerate(zip(trail[:-1], trail[1:])):
                xy = np.array([[float(a["x"]), float(a["y"])], [float(b["x"]), float(b["y"])]]) - center
                frac = (j + 1) / max(1, len(trail) - 1)
                ax.plot(xy[:, 0], xy[:, 1], color="#38BDF8", lw=0.45 + 1.35 * frac, alpha=0.10 + 0.65 * frac, zorder=5)

        ax.add_patch(Polygon(np.asarray(body.exterior.coords), fc=vcolor, ec="#0F172A", lw=0.45, zorder=8))
        # Subtle white front windshield line to clearly show heading
        normal = np.array([-direction[1], direction[0]])
        wind = front - 1.15 * direction
        ax.plot([wind[0] - 0.58 * normal[0], wind[0] + 0.58 * normal[0]],
                [wind[1] - 0.58 * normal[1], wind[1] + 0.58 * normal[1]],
                color="#F8FAFC", lw=0.65, zorder=9)

    ax.set(xlim=(XMIN, XMAX), ylim=(YMIN, YMAX), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set(color="#000000", linewidth=0.85)

    # Compact crisp 2-line telemetry pill tucked 100% inside empty NW urban block (zero road contact!)
    badge = f"M: {moving_cnt}\nS: {stopped_cnt}"
    ax.text(
        0.035, 0.955, badge,
        transform=ax.transAxes, ha="left", va="top", fontsize=8.4, fontweight="bold",
        color="#000000", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#0F172A", lw=0.65, alpha=0.96),
        zorder=12,
    )

    if show_scale:
        # Scale bar in empty SW block
        ax.plot([-40, -20], [-30.5, -30.5], color="#000000", lw=2.0, zorder=12)
        ax.text(-30, -28.0, "20 m", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#000000", zorder=12)
        # North arrow in empty NE block
        ax.annotate(
            "N", xy=(35.5, 33.5), xytext=(35.5, 21.5),
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#000000",
            arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.1),
            zorder=12,
        )
    return moving_cnt, stopped_cnt


def main():
    net = dict(network())
    center = net["center"]
    pavement = build_pavement(net, center)

    all_methods = ["VP-DFST", "CGC-Statutory", "PPO", "Max-Pressure", "CWM-DAG"]
    tracks_map = {}
    byt_map = {}
    ts_grid = [round(T0 + 0.2 * k, 1) for k in range(int(round((T1 - T0) / 0.2)) + 1)]
    telemetry = {}

    for m in all_methods:
        trks, byt = load_window(m, center)
        tracks_map[m] = trks
        byt_map[m] = byt
        sp_series, st_series, mv_series = [], [], []
        for t in ts_grid:
            rows = byt.get(t, [])
            spds = [float(r["speed"]) for r in rows]
            sp_series.append(float(np.mean(spds)) if spds else 0.0)
            st_series.append(sum(v <= STOP_THRESH for v in spds))
            mv_series.append(sum(v > STOP_THRESH for v in spds))
        telemetry[m] = dict(
            times=ts_grid,
            speed=sp_series,
            stopped=st_series,
            moving=mv_series,
            mean_speed=float(np.mean(sp_series)),
            mean_stopped=float(np.mean(st_series)),
            mean_moving=float(np.mean(mv_series)),
            keyframes={
                str(kt): dict(
                    moving=sum(float(r["speed"]) > STOP_THRESH for r in byt.get(kt, [])),
                    stopped=sum(float(r["speed"]) <= STOP_THRESH for r in byt.get(kt, [])),
                    mean_speed=float(np.mean([float(r["speed"]) for r in byt.get(kt, [])])) if byt.get(kt) else 0.0,
                )
                for kt in KEY_TIMES
            },
        )

    STATS_JSON.write_text(json.dumps(telemetry, indent=2))

    # Build Figure: 4x4 spatiotemporal filmstrip + 3 synchronized telemetry strips
    fig = plt.figure(figsize=(9.2, 11.6))

    # Header banner & vehicle legend (ample vertical separation from t1..t4!)
    fig.text(
        0.50, 0.988,
        "Junction 82: 3000 veh/h · p = 100% (seed 73) · Core Window [-44, 44] m × [-38, 38] m · M: moving, S: stopped (v ≤ 1.5 m/s)",
        ha="center", va="top", fontsize=9.6, color="#000000",
    )
    veh_handles = [
        Patch(fc="#0EA5E9", ec="#0F172A", lw=0.6, label="Moving ICV (v > 1.5 m/s) + 2.4 s trail"),
        Patch(fc="#DC2626", ec="#0F172A", lw=0.6, label="Stopped / Queued (v ≤ 1.5 m/s)"),
        Line2D([0], [0], color="#F59E0B", ls="--", lw=1.0, label="Conflict-zone boundary"),
    ]
    fig.legend(
        handles=veh_handles, loc="upper center", bbox_to_anchor=(0.50, 0.968),
        ncol=3, frameon=False, fontsize=9.4, handlelength=1.8, columnspacing=1.5,
    )

    # Top filmstrip GridSpec (4 rows x 4 cols)
    gs_top = GridSpec(
        4, 4, figure=fig,
        left=0.04, right=0.98, top=0.892, bottom=0.290,
        wspace=0.06, hspace=0.29,
    )

    # Column timestamp headers cleanly positioned between legend (0.945) and row (a) title (0.902)
    col_labels = [f"t{i+1} = {kt:.1f} s" for i, kt in enumerate(KEY_TIMES)]

    for r_idx, (m, base_label) in enumerate(FILM_METHODS):
        tinfo = telemetry[m]
        row_title = (
            f"{base_label}   [mean: {tinfo['mean_speed']:.2f} m/s, "
            f"{tinfo['mean_stopped']:.1f} stopped, {tinfo['mean_moving']:.1f} moving]"
        )
        for c_idx, kt in enumerate(KEY_TIMES):
            ax = fig.add_subplot(gs_top[r_idx, c_idx])
            draw_frame(
                ax, net, pavement, center,
                byt_map[m].get(kt, []), tracks_map[m], kt,
                show_scale=(r_idx == 0 and c_idx == 0),
            )
            if r_idx == 0:
                ax.text(
                    0.50, 1.24, col_labels[c_idx],
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold", color="#000000",
                )
            if c_idx == 0:
                ax.text(
                    0.0, 1.05, row_title,
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=9.3, fontweight="bold", color="#000000",
                )

    # Curve legend sitting cleanly between filmstrip and 3 telemetry strips
    curve_handles = [
        Line2D([0], [0], color=CURVE_STYLE[m]["color"], ls=CURVE_STYLE[m]["ls"],
               lw=CURVE_STYLE[m]["lw"], label=CURVE_STYLE[m]["label"])
        for m in all_methods
    ]
    fig.legend(
        handles=curve_handles, loc="upper center", bbox_to_anchor=(0.51, 0.274),
        ncol=5, frameon=False, fontsize=8.8, handlelength=2.0, columnspacing=0.95,
    )

    # Bottom synchronized telemetry GridSpec (3 rows x 1 col)
    gs_bot = GridSpec(
        3, 1, figure=fig,
        left=0.10, right=0.98, top=0.242, bottom=0.050,
        hspace=0.22,
    )
    panels = [
        ("speed",   "Mean speed\n(m/s)",     (0, 12.2), [0, 4, 8, 12]),
        ("stopped", "Stopped\n(veh)",        (-0.8, 27.5), [0, 8, 16, 24]),
        ("moving",  "Moving\n(veh)",         (-0.4, 11.2), [0, 4, 8]),
    ]
    for p_idx, (key, ylabel, ylim, yticks) in enumerate(panels):
        ax = fig.add_subplot(gs_bot[p_idx, 0])
        for kt in KEY_TIMES:
            ax.axvline(kt, color="#94A3B8", ls=":", lw=0.85, zorder=1)
        for m in all_methods:
            st = CURVE_STYLE[m]
            z = 6 if m == "CWM-DAG" else 3
            ax.plot(ts_grid, telemetry[m][key], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=z)
        ax.set_xlim(T0, T1)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xticks(KEY_TIMES)
        ax.set_ylabel(ylabel, fontsize=9.5, color="#000000", labelpad=6)
        ax.grid(axis="y", color="#CBD5E1", ls=":", lw=0.6, zorder=0)
        ax.tick_params(axis="both", direction="in", top=True, right=True, labelsize=9.2, colors="#000000")
        if p_idx < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xticklabels([f"{kt:.0f}" for kt in KEY_TIMES])
            ax.set_xlabel("Simulation time (s)", fontsize=10.2, color="#000000", labelpad=4)

    for dst in (OUT_PDF, SCRATCH_PDF):
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=300)
    for dst in (OUT_PNG, SCRATCH_PNG, ART_PNG):
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=300)
    plt.close(fig)
    print("Saved Fig. 9 masterpiece successfully!")
    for m in all_methods:
        t = telemetry[m]
        print(f"  {m:14s}: mean_v={t['mean_speed']:.2f} m/s, mean_S={t['mean_stopped']:.2f}, mean_M={t['mean_moving']:.2f}")


if __name__ == "__main__":
    main()
