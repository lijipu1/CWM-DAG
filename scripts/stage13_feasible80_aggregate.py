#!/usr/bin/env python3
"""
Aggregate and verify the complete 40-cell (80-scenario: Zone I + Zone III, seeds 42 & 73)
x 12-method feasible-domain benchmark (960 episodes total).

Produces:
  - stage13_evidence/feasible80_master_results.json
  - stage13_evidence/feasible80_summary_tables.txt  (human-readable verification dump)
"""
import csv
import gzip
import hashlib
import json
import math
import statistics
import sys
from itertools import combinations, groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.stage13_common import EVIDENCE, OUT, SOURCE, case_name, sha, write
from scripts.stage13_feasible80_runner import SOTA, compute_feasible_80, existing_episode_dir
from scripts.stage13_measurements import read_rows


def freeze_opportunity_ledger(case):
    """Freeze offline native geometric opportunity ledger from NonCoop-Rule trajectory."""
    cn = case_name(case)
    # Reuse Stage 12 canonical opportunity ledger if it already exists
    s12_opp = ROOT / "stage12_evidence/opportunities" / f"{cn}.json"
    if s12_opp.exists():
        return json.loads(s12_opp.read_text()), s12_opp

    dest = EVIDENCE / "opportunities" / f"{cn}.json"
    grp, ep_dir = existing_episode_dir(case, "NonCoop-Rule")
    assert ep_dir is not None, f"Missing NonCoop-Rule episode for {cn}"
    complete = json.loads((ep_dir / "complete.json").read_text())
    src_dir = ROOT / complete["reused_from"] if complete.get("reused_from") else ep_dir
    traj_path = src_dir / "pair/controlled/vehicle_trajectory.csv"
    if not traj_path.exists():
        traj_path = Path(str(traj_path) + ".gz")
    assert traj_path.exists(), f"Missing trajectory for NonCoop-Rule {cn}"
    traj_sha = sha(traj_path)

    if dest.exists():
        rec = json.loads(dest.read_text())
        if rec.get("trajectory_sha256") == traj_sha:
            return rec, dest

    from scripts.stage10_metrics import geometry
    from scripts.stage12_config import calibrated_gap_config as gap_config
    from src.control.conflict_gap_controller import ConflictGapConfig, ConflictGapController, _Vehicle, _travel_time

    c = object.__new__(ConflictGapController)
    c.geometry = geometry()
    c.gap_config = ConflictGapConfig.from_mapping(gap_config("CGC-Statutory"))
    cfg = c.gap_config
    opportunities = set()
    with (gzip.open(traj_path, "rt") if traj_path.suffix == ".gz" else traj_path.open()) as f:
        for now, frame in groupby(csv.DictReader(f), lambda r: float(r["simulation_time"])):
            live = []
            for r in frame:
                if r["vehicle_type"] != "ICV" or r["inside_target_junction"] == "True":
                    continue
                if not r["distance_to_stop_line"]:
                    continue
                distance = float(r["distance_to_stop_line"])
                if distance < 0 or distance > cfg.prediction_zone_m:
                    continue
                state = SimpleNamespace(lane_id=r["lane_id"], movement_id=r["movement_id"])
                conn = (
                    c.geometry.topology_connection_for(state)
                    if cfg.connection_mapping == "topology_v1"
                    else c.geometry.connection_for(state)
                )
                if conn is None or r["edge_id"] == conn.outgoing_edge:
                    continue
                v = _Vehicle(
                    r["vehicle_id"], "ICV", conn, -distance,
                    float(r["speed"]), float(r["acceleration"]),
                    False, distance, r["lane_id"], speed_factor=1.0,
                    approach_hold=(
                        c.geometry.approach_holds.get(conn.from_lane)
                        if cfg.preconflict_hold_guard and distance <= cfg.control_zone_m
                        else None
                    ),
                )
                if not c._committed(v):
                    live.append(v)
            for u, v in combinations(live, 2):
                a, b = u.connection.from_lane, v.connection.from_lane
                for i, (su, sv, merge, bu, bv) in enumerate(c.geometry.conflicts.get((a, b), ())):
                    tu = c._free_flow_time(u, now) + _travel_time(
                        max(0.0, su - bu - u.planning_hold), c._inside_limit(u), cfg.icv_plan_acceleration_mps2, c._inside_limit(u)
                    )
                    tv = c._free_flow_time(v, now) + _travel_time(
                        max(0.0, sv - bv - v.planning_hold), c._inside_limit(v), cfg.icv_plan_acceleration_mps2, c._inside_limit(v)
                    )
                    if abs(tu - tv) <= cfg.reciprocal_window_s:
                        opportunities.add((u.vehicle_id, v.vehicle_id, a, b, i) if a < b else (v.vehicle_id, u.vehicle_id, b, a, i))

    rec = dict(
        case=list(case),
        trajectory_sha256=traj_sha,
        opportunities=sorted(opportunities),
        schema="stage13_offline_native_geometric_opportunities_v1",
        window_s=cfg.reciprocal_window_s,
    )
    write(dest, rec)
    return rec, dest


def ssm_breakdown(src_dir, method, vehicle_rows):
    """Return exact geometry-validated TTC, PET, DRAC, and Any-3 critical encounter counts."""
    from src.evaluation.surrogate_safety import summarize_geometry_validated_ssm

    ssm_path = src_dir / "pair/controlled/ssm.xml"
    traj_path = src_dir / "pair/controlled/vehicle_trajectory.csv"
    tmp_files = []
    try:
        if not ssm_path.exists():
            gz = Path(str(ssm_path) + ".gz")
            tmp_ssm = Path(f"/tmp/f80_ssm_{os.getpid()}.xml")
            with gzip.open(gz, "rb") as fin, tmp_ssm.open("wb") as fout:
                fout.write(fin.read())
            ssm_path = tmp_ssm
            tmp_files.append(tmp_ssm)
        if not traj_path.exists():
            gz = Path(str(traj_path) + ".gz")
            tmp_traj = Path(f"/tmp/f80_traj_{os.getpid()}.csv")
            with gzip.open(gz, "rb") as fin, tmp_traj.open("wb") as fout:
                fout.write(fin.read())
            traj_path = tmp_traj
            tmp_files.append(tmp_traj)
        safety = summarize_geometry_validated_ssm(
            ssm_path,
            trajectory_path=traj_path,
            movement_map_path=ROOT / "data/metadata/movement_map.json",
            conflict_matrix_path=ROOT / "data/metadata/junction_82_conflict_matrix.json",
            net_path=ROOT / ("data/sumo/chongqing_full_signal82.net.xml" if method in ("Signal-Control", "Max-Pressure") else "data/sumo/chongqing_full.net.xml"),
            vehicle_types={r["vehicle_id"]: r["vehicle_type"] for r in vehicle_rows},
            begin_time=0.0,
            end_time=840.0,
        )
        return dict(
            ttc=int(safety["critical_ttc_conflict_count"]),
            pet=int(safety["critical_pet_conflict_count"]),
            drac=int(safety["critical_drac_conflict_count"]),
            any3=int(safety["critical_encounter_count"]),
        )
    finally:
        for tf in tmp_files:
            tf.unlink(missing_ok=True)


import os


def main():
    from scripts.stage10_metrics import passages

    feasible_cells, scenarios = compute_feasible_80()
    print(f"Aggregating {len(feasible_cells)} feasible cells ({len(scenarios)} scenarios) x {len(SOTA)} methods = {len(scenarios)*len(SOTA)} runs...", flush=True)

    # 1. Verify all 960 episodes exist and freeze all 80 opportunity ledgers
    ledgers = {}
    for case in scenarios:
        rec, lpath = freeze_opportunity_ledger(case)
        ledgers[case] = (rec["opportunities"], sha(lpath))
    print(f"Frozen all {len(ledgers)} opportunity ledgers (total opportunities = {sum(len(v[0]) for v in ledgers.values()):,}).", flush=True)

    # Cache for rolling interweaving & SSM breakdown to avoid recomputing if re-run
    cache_path = EVIDENCE / "feasible80_derived_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    episodes = []
    missing = []
    icv_tl_by_method = {m: [] for m in SOTA}
    icv_w_by_method = {m: [] for m in SOTA}
    hdv_tl_by_method = {m: [] for m in SOTA}
    hdv_w_by_method = {m: [] for m in SOTA}

    # Verify per-scenario route & population pairing
    route_by_case = {}
    pop_by_case = {}

    for idx_c, case in enumerate(scenarios, 1):
        cn = case_name(case)
        opps, ledger_sha = ledgers[case]
        for method in SOTA:
            grp, ep_dir = existing_episode_dir(case, method)
            if ep_dir is None:
                missing.append((case, method))
                continue
            complete = json.loads((ep_dir / "complete.json").read_text())
            assert sha(ep_dir / "metrics.json") == complete["metrics_sha256"], f"Metrics sha mismatch: {ep_dir}"
            m = json.loads((ep_dir / "metrics.json").read_text())
            assert m["physical_audit"]["hdv_commands_zero"]
            assert m["physical_audit"]["full_generated_denominator"]
            assert m["physical_audit"]["time_to_teleport"] == -1
            assert m["physical_audit"]["collision_check_junctions"]

            route_by_case.setdefault(case, set()).add(m["route_sha256"])
            pop_by_case.setdefault(case, set()).add(m["generated_population"])

            src_dir = ROOT / complete["reused_from"] if complete.get("reused_from") else ep_dir
            veh_rows = read_rows(src_dir / "pair/controlled/vehicle_summary.csv")
            assert len(veh_rows) == m["generated_population"]

            # Collect pooled vehicle distributions for exact Table 7 & Fig. 12
            for r in veh_rows:
                w = float(r["waiting_time"] or 0.0)
                tl = float(r["time_loss"] or 0.0)
                if r["vehicle_type"] == "ICV":
                    icv_w_by_method[method].append(w)
                    icv_tl_by_method[method].append(tl)
                else:
                    hdv_w_by_method[method].append(w)
                    hdv_tl_by_method[method].append(tl)

            ckey = f"{cn}__{method}__{complete['metrics_sha256']}"
            if ckey in cache and cache[ckey].get("ledger_sha") == ledger_sha:
                derived = cache[ckey]
            else:
                # Rolling interweaving
                if m.get("rolling_interweaving") and grp == "canonical":
                    roll = m["rolling_interweaving"]
                else:
                    traj_rows = read_rows(src_dir / "pair/controlled/vehicle_trajectory.csv")
                    p_map = passages(traj_rows, opps)
                    rcnt = sum(
                        all(
                            p["entered"] and p["cleared"] and p["minimum_speed_mps"] is not None and p["minimum_speed_mps"] >= 3.0
                            for p in (p_map[(u, a, b, i)], p_map[(v, b, a, i)])
                        )
                        for u, v, a, b, i in opps
                    )
                    roll = dict(count=int(rcnt), denominator=len(opps), rate_pct=100.0 * rcnt / len(opps) if opps else None)

                # SSM breakdown (TTC, PET, DRAC, Any-3)
                ssm = ssm_breakdown(src_dir, method, veh_rows)
                assert ssm["any3"] == int(m["any3_conflicts"]), f"Any-3 mismatch on {cn} {method}: {ssm['any3']} vs {m['any3_conflicts']}"

                derived = dict(rolling=roll, ssm=ssm, ledger_sha=ledger_sha)
                cache[ckey] = derived

            ep_rec = dict(
                case=list(case),
                method=method,
                source_group=grp,
                metrics_path=str((ep_dir / "metrics.json").relative_to(ROOT)),
                metrics_sha256=complete["metrics_sha256"],
                route_sha256=m["route_sha256"],
                generated_population=int(m["generated_population"]),
                completed=int(m["completed"]),
                hourly_throughput_vph=float(m["hourly_throughput_vph"]),
                All=m["All"],
                ICV=m["ICV"],
                HDV=m["HDV"],
                harsh_brakes_lt_3_0=int(m["harsh_brakes_lt_3_0"]),
                emergency_brakes_le_4_4=int(m["emergency_brakes_le_4_4"]),
                icv_collisions=int(m["icv_collisions"]),
                total_collisions=int(m["total_collisions"]),
                hdv_only_collisions=int(m["total_collisions"]) - int(m["icv_collisions"]),
                any3_conflicts=int(m["any3_conflicts"]),
                ssm=derived["ssm"],
                rolling_interweaving=derived["rolling"],
                total_fuel_mg=float(m["total_fuel_mg"]),
                total_distance_m=float(m["total_distance_m"]),
                mean_fuel_ml_per_vehicle=float(m["mean_fuel_ml_per_vehicle"]),
                fuel_l_per_100km=float(m["fuel_l_per_100km"]) if m.get("fuel_l_per_100km") is not None else None,
            )
            episodes.append(ep_rec)
        if idx_c % 10 == 0 or idx_c == len(scenarios):
            write(cache_path, cache)
            print(f"  Processed {idx_c}/{len(scenarios)} scenarios...", flush=True)

    assert not missing, f"Missing {len(missing)} episodes: {missing[:10]}"
    assert len(episodes) == 960
    for case in scenarios:
        assert len(route_by_case[case]) == 1, f"Route mismatch for {case}"
        assert len(pop_by_case[case]) == 1, f"Pop mismatch for {case}"
    print("Verified 960/960 episodes, 100% paired routes and populations!", flush=True)

    # 2. Overall method summaries (Table 4 + Table 7)
    methods_summary = {}
    for m in SOTA:
        eps = [e for e in episodes if e["method"] == m]
        assert len(eps) == 80
        n_all = sum(e["generated_population"] for e in eps)
        n_icv = sum(e["ICV"]["n"] for e in eps)
        n_hdv = sum(e["HDV"]["n"] for e in eps)
        comp = sum(e["completed"] for e in eps)
        all_w = sum(e["All"]["mean_waiting_s"] * e["generated_population"] for e in eps) / n_all
        all_tl = sum(e["All"]["mean_time_loss_s"] * e["generated_population"] for e in eps) / n_all
        icv_w = sum(e["ICV"]["mean_waiting_s"] * e["ICV"]["n"] for e in eps) / n_icv
        icv_tl = sum(e["ICV"]["mean_time_loss_s"] * e["ICV"]["n"] for e in eps) / n_icv
        hdv_w = sum((e["HDV"]["mean_waiting_s"] or 0.0) * e["HDV"]["n"] for e in eps) / n_hdv
        hdv_tl = sum((e["HDV"]["mean_time_loss_s"] or 0.0) * e["HDV"]["n"] for e in eps) / n_hdv
        thr = float(np.mean([e["hourly_throughput_vph"] for e in eps]))
        roll_num = sum(e["rolling_interweaving"]["count"] for e in eps)
        roll_den = sum(e["rolling_interweaving"]["denominator"] for e in eps)
        roll_pct = 100.0 * roll_num / roll_den
        jerk_sum = sum(e["All"]["jerk_sum"] for e in eps)
        jerk_n = sum(e["All"]["jerk_samples"] for e in eps)
        jerk = jerk_sum / jerk_n
        mass = sum(e["total_fuel_mg"] for e in eps)
        dist = sum(e["total_distance_m"] for e in eps)
        fuel_ml = mass / 740.0 / n_all
        fuel_l100 = 100.0 * mass / 740000.0 / (dist / 1000.0)

        icv_tl_arr = np.asarray(icv_tl_by_method[m], dtype=float)
        icv_w_arr = np.asarray(icv_w_by_method[m], dtype=float)
        assert len(icv_tl_arr) == n_icv
        assert len(hdv_tl_by_method[m]) == n_hdv

        methods_summary[m] = dict(
            episodes=80,
            n_all=int(n_all),
            n_icv=int(n_icv),
            n_hdv=int(n_hdv),
            completed=int(comp),
            completion_rate_pct=100.0 * comp / n_all,
            incomplete_episodes=sum(e["completed"] < e["generated_population"] for e in eps),
            icv_waiting_s=icv_w,
            icv_time_loss_s=icv_tl,
            all_waiting_s=all_w,
            all_time_loss_s=all_tl,
            hdv_waiting_s=hdv_w,
            hdv_time_loss_s=hdv_tl,
            hourly_throughput_vph=thr,
            rolling_count=int(roll_num),
            rolling_denominator=int(roll_den),
            rolling_rate_pct=roll_pct,
            mean_abs_jerk_mps3=jerk,
            mean_fuel_ml_per_vehicle=fuel_ml,
            fuel_l_per_100km=fuel_l100,
            icv_p95_time_loss_s=float(np.quantile(icv_tl_arr, 0.95)),
            icv_p99_time_loss_s=float(np.quantile(icv_tl_arr, 0.99)),
            icv_p95_waiting_s=float(np.quantile(icv_w_arr, 0.95)),
            icv_p99_waiting_s=float(np.quantile(icv_w_arr, 0.99)),
            sum_counts=dict(
                ttc=sum(e["ssm"]["ttc"] for e in eps),
                pet=sum(e["ssm"]["pet"] for e in eps),
                drac=sum(e["ssm"]["drac"] for e in eps),
                any3=sum(e["any3_conflicts"] for e in eps),
                harsh_brakes_lt_3_0=sum(e["harsh_brakes_lt_3_0"] for e in eps),
                emergency_brakes_le_4_4=sum(e["emergency_brakes_le_4_4"] for e in eps),
                icv_collisions=sum(e["icv_collisions"] for e in eps),
                hdv_only_collisions=sum(e["hdv_only_collisions"] for e in eps),
                total_collisions=sum(e["total_collisions"] for e in eps),
            ),
            any3_per_1000_vehicles=1000.0 * sum(e["any3_conflicts"] for e in eps) / n_all,
        )

    nc_hdv_tl = methods_summary["NonCoop-Rule"]["hdv_time_loss_s"]
    for m in SOTA:
        methods_summary[m]["delta_hdv_time_loss_s"] = methods_summary[m]["hdv_time_loss_s"] - nc_hdv_tl

    # 3. Scenario-paired two-sided Wilcoxon signed-rank tests + Holm correction (80 scenarios, CWM-DAG minus baseline)
    ep_map = {(tuple(e["case"]), e["method"]): e for e in episodes}
    wilcoxon_results = {}
    metrics_w = [
        ("all_waiting_s", lambda e: e["All"]["mean_waiting_s"]),
        ("all_time_loss_s", lambda e: e["All"]["mean_time_loss_s"]),
        ("icv_waiting_s", lambda e: e["ICV"]["mean_waiting_s"]),
        ("icv_time_loss_s", lambda e: e["ICV"]["mean_time_loss_s"]),
    ]
    baselines = [m for m in SOTA if m != "CWM-DAG"]
    for m in baselines:
        wilcoxon_results[m] = {}
        for key, fn in metrics_w:
            deltas = [fn(ep_map[(c, "CWM-DAG")]) - fn(ep_map[(c, m)]) for c in scenarios]
            pval = float(wilcoxon(deltas, alternative="two-sided", zero_method="wilcox").pvalue) if any(deltas) else 1.0
            wilcoxon_results[m][key] = dict(
                mean_delta=float(np.mean(deltas)),
                median_delta=float(np.median(deltas)),
                raw_p=pval,
                n_scenarios=len(deltas),
                wins=sum(d < 0 for d in deltas),
            )
    for key, _ in metrics_w:
        ordered = sorted(baselines, key=lambda m: wilcoxon_results[m][key]["raw_p"])
        prev = 0.0
        for rank, m in enumerate(ordered):
            adj = min(1.0, wilcoxon_results[m][key]["raw_p"] * (len(ordered) - rank))
            prev = max(prev, adj)
            wilcoxon_results[m][key]["holm_p"] = prev

    # 4. Per-demand disaggregated tables (Table 5: 1800-3000 Zone III; Appendix A1: 800/1200/1600; A2: 2000/2400/2800/3000)
    per_demand = {}
    for q in sorted({c[0] for c in scenarios}):
        per_demand[str(q)] = {}
        q_cases = [c for c in scenarios if c[0] == q]
        for m in SOTA:
            eps = [ep_map[(c, m)] for c in q_cases]
            n = sum(e["generated_population"] for e in eps)
            comp = sum(e["completed"] for e in eps)
            per_demand[str(q)][m] = dict(
                episodes=len(eps),
                pens=sorted({c[1] for c in q_cases}),
                all_waiting_s=sum(e["All"]["mean_waiting_s"] * e["generated_population"] for e in eps) / n,
                all_time_loss_s=sum(e["All"]["mean_time_loss_s"] * e["generated_population"] for e in eps) / n,
                completion_rate_pct=100.0 * comp / n,
                hourly_throughput_vph=float(np.mean([e["hourly_throughput_vph"] for e in eps])),
            )

    # 5. Exact CDF quantiles for Fig. 12 (500 points + tail max)
    cdf_methods = ("NonCoop-Rule", "Signal-Control", "Max-Pressure", "PPO", "CWM-DAG")
    icv_tl_cdf = {}
    for m in cdf_methods:
        xs = np.sort(np.asarray(icv_tl_by_method[m], dtype=float))
        qs = np.linspace(0.0, 1.0, 501)
        icv_tl_cdf[m] = dict(x=[float(v) for v in np.quantile(xs, qs)], y=[float(v) for v in qs])

    out = dict(
        complete=True,
        feasible_cells=[list(c) for c in feasible_cells],
        scenarios=[list(c) for c in scenarios],
        n_cells=len(feasible_cells),
        n_scenarios=len(scenarios),
        n_episodes=len(episodes),
        n_all_vehicles=methods_summary["CWM-DAG"]["n_all"],
        n_icv_vehicles=methods_summary["CWM-DAG"]["n_icv"],
        n_hdv_vehicles=methods_summary["CWM-DAG"]["n_hdv"],
        total_native_opportunities=methods_summary["CWM-DAG"]["rolling_denominator"],
        methods=methods_summary,
        wilcoxon_80=wilcoxon_results,
        per_demand=per_demand,
        icv_tl_cdf=icv_tl_cdf,
    )
    write(EVIDENCE / "feasible80_master_results.json", out)

    # Print clean summary for immediate inspection
    lines = []
    lines.append(f"=== FEASIBLE 80-SCENARIO (40 CELLS) MASTER SUMMARY ===")
    lines.append(f"Vehicles: All={out['n_all_vehicles']:,} | ICV={out['n_icv_vehicles']:,} | HDV={out['n_hdv_vehicles']:,} | Native Opps={out['total_native_opportunities']:,}")
    lines.append("\n--- TABLE 4 (OVERALL 80 SCENARIOS) ---")
    lines.append(f"{'Method':16s} | {'ICV_W':>6s} {'All_W':>6s} {'All_TL':>6s} {'Thr':>7s} {'Comp%':>6s} {'Roll%':>5s} {'Jerk':>5s} {'Fuel':>6s} {'Any3':>5s} {'Harsh':>6s} {'ICV/HDV':>7s}")
    for m in SOTA:
        d = methods_summary[m]
        sc = d["sum_counts"]
        lines.append(
            f"{m:16s} | {d['icv_waiting_s']:6.2f} {d['all_waiting_s']:6.2f} {d['all_time_loss_s']:6.2f} "
            f"{d['hourly_throughput_vph']:7.1f} {d['completion_rate_pct']:6.2f} {d['rolling_rate_pct']:5.1f} "
            f"{d['mean_abs_jerk_mps3']:5.3f} {d['mean_fuel_ml_per_vehicle']:6.2f} {sc['any3']:5d} {sc['harsh_brakes_lt_3_0']:6d} "
            f"{sc['icv_collisions']:2d}/{sc['hdv_only_collisions']:<3d}"
        )
    lines.append("\n--- TABLE 6 (WILCOXON + HOLM, 80 SCENARIOS, CWM-DAG minus Baseline) ---")
    for m in baselines:
        w = wilcoxon_results[m]
        lines.append(
            f"{m:16s} | AllW={w['all_waiting_s']['mean_delta']:+7.3f} (p={w['all_waiting_s']['holm_p']:.2e}) | "
            f"AllTL={w['all_time_loss_s']['mean_delta']:+7.3f} (p={w['all_time_loss_s']['holm_p']:.2e}) | "
            f"ICVW={w['icv_waiting_s']['mean_delta']:+7.3f} (p={w['icv_waiting_s']['holm_p']:.2e}) | "
            f"ICVTL={w['icv_time_loss_s']['mean_delta']:+7.3f} (p={w['icv_time_loss_s']['holm_p']:.2e})"
        )
    lines.append("\n--- TABLE 7 (HDV EXTERNALITY, ICV P95/P99 TL, SSM) ---")
    for m in SOTA:
        d = methods_summary[m]
        sc = d["sum_counts"]
        lines.append(
            f"{m:16s} | HDV_W={d['hdv_waiting_s']:6.2f} HDV_TL={d['hdv_time_loss_s']:6.2f} dHDV={d['delta_hdv_time_loss_s']:+6.2f} | "
            f"ICV_P95={d['icv_p95_time_loss_s']:6.2f} P99={d['icv_p99_time_loss_s']:6.2f} | "
            f"TTC={sc['ttc']:4d} PET={sc['pet']:4d} DRAC={sc['drac']:4d} Any3={sc['any3']:4d} Col={sc['total_collisions']}({sc['icv_collisions']})"
        )
    summary_txt = "\n".join(lines) + "\n"
    (EVIDENCE / "feasible80_summary_tables.txt").write_text(summary_txt, encoding="utf-8")
    print(summary_txt, flush=True)


if __name__ == "__main__":
    main()
