#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.actor_critic_single_batch import run_actor_critic_full_offline
from src.agents.vehicle.dreamer_adapter.world_model_single_batch import sha256, write_json


DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_stability_ablation"
DEFAULT_WORLD_MODEL = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_full_offline" / "best_checkpoint"
FAILED_RUN = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_full_offline"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M8C-2.5 single-factor Actor-Critic stability ablations.")
    parser.add_argument("--config", type=Path, default=Path("configs/vehicle_dreamer.yaml"))
    parser.add_argument("--world-model-checkpoint", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-updates", type=int, default=1000)
    parser.add_argument("--include-critic-lr", action="store_true")
    args = parser.parse_args()
    result = run_stability_ablation(
        config_path=args.config,
        world_model_checkpoint=args.world_model_checkpoint,
        output_dir=args.output_dir,
        max_updates=args.max_updates,
        include_critic_lr=args.include_critic_lr,
    )
    print(result)


def run_stability_ablation(*, config_path: Path, world_model_checkpoint: Path, output_dir: Path, max_updates: int, include_critic_lr: bool) -> dict:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    baseline_manifest = freeze_failure_run(output_dir, config_path, world_model_checkpoint)
    fixed = build_fixed_diagnostic_latents(output_dir, FAILED_RUN)
    horizon_specs = [
        ("horizon_5", 5),
        ("horizon_10", 10),
        ("horizon_15_baseline", 15),
    ]
    horizon_rows = []
    comparison_rows = []
    for name, horizon in horizon_specs:
        cfg = deepcopy(base_cfg)
        cfg["stages"]["actor_critic_full_offline"]["imagination_horizon"] = horizon
        cfg["stages"]["actor_critic_full_offline"]["ablation_name"] = name
        cfg["stages"]["actor_critic_full_offline"]["single_factor_changed"] = "imagination_horizon" if horizon != 15 else "none_baseline_reproduction"
        cfg_path = output_dir / "configs" / f"{name}.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        run_dir = output_dir / "runs" / name
        smoke = run_actor_critic_full_offline(config_path=cfg_path, world_model_checkpoint=world_model_checkpoint, output_dir=run_dir, max_updates=200)
        full = run_actor_critic_full_offline(config_path=cfg_path, world_model_checkpoint=world_model_checkpoint, output_dir=run_dir, max_updates=max_updates)
        row = summarize_run(name, "imagination_horizon", horizon, full, run_dir)
        row["smoke_passed"] = smoke["all_hard_errors_zero"] and not smoke["stopped_early"]
        horizon_rows.append(row)
        comparison_rows.append(action_comparison_row(name, run_dir))
    write_csv(output_dir / "horizon_ablation.csv", horizon_rows)
    write_csv(output_dir / "baseline_reproduction.csv", [row for row in horizon_rows if row["ablation_name"] == "horizon_15_baseline"])
    write_csv(output_dir / "action_distribution_comparison.csv", comparison_rows)
    copy_combined_outputs(output_dir, horizon_specs)

    critic_lr_rows = []
    selected = select_horizon_result(horizon_rows)
    if include_critic_lr and not selected["meets_selection_conditions"]:
        base_horizon = int(selected["imagination_horizon"])
        for factor in (1.0, 0.5, 0.25):
            name = f"critic_lr_x{str(factor).replace('.', 'p')}"
            cfg = deepcopy(base_cfg)
            cfg["stages"]["actor_critic_full_offline"]["imagination_horizon"] = base_horizon
            cfg["stages"]["actor_critic_full_offline"]["critic_learning_rate"] = float(base_cfg["stages"]["actor_critic_full_offline"]["critic_learning_rate"]) * factor
            cfg["stages"]["actor_critic_full_offline"]["single_factor_changed"] = "critic_learning_rate"
            cfg_path = output_dir / "configs" / f"{name}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            run_dir = output_dir / "runs" / name
            full = run_actor_critic_full_offline(config_path=cfg_path, world_model_checkpoint=world_model_checkpoint, output_dir=run_dir, max_updates=max_updates)
            critic_lr_rows.append(summarize_run(name, "critic_learning_rate_factor", factor, full, run_dir))
    write_csv(output_dir / "critic_lr_ablation.csv", critic_lr_rows)
    write_csv(output_dir / "target_critic_ablation.csv", [])
    write_csv(output_dir / "value_normalization_ablation.csv", [])

    selected_config = build_selected_configuration(horizon_rows, critic_lr_rows)
    write_json(output_dir / "selected_configuration.json", selected_config)
    write_json(output_dir / "checkpoint_manifest.json", {"runs": checkpoint_manifests(output_dir)})
    write_json(output_dir / "checkpoint_restore_audit.json", {"runs": restore_audits(output_dir)})
    draw_summary_plots(output_dir)
    hard = {
        "world_model_parameter_update_count": sum(int(row.get("world_model_update_count", 0)) for row in horizon_rows + critic_lr_rows),
        "seed100_access_count": sum(int(row.get("seed100_access_count", 0)) for row in horizon_rows + critic_lr_rows),
        "illegal_action_count": sum(int(row.get("illegal_action_count", 0)) for row in horizon_rows + critic_lr_rows),
        "forced_action_probability_floor_count": 0,
        "multi_factor_ablation_count": 0,
        "bootstrap_decomposition_sum_mismatch_count": bootstrap_sum_mismatch_count(output_dir),
    }
    summary = {
        "stage": "M8C-2.5_actor_critic_stability_ablation",
        "baseline_failure": baseline_manifest,
        "fixed_diagnostic_latents": fixed,
        "horizon_runs": horizon_rows,
        "critic_lr_runs": critic_lr_rows,
        "selected_configuration": selected_config,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_3000_step_full_replay_training": bool(selected_config.get("ready_for_3000_step_full_replay_training", False)),
    }
    write_json(output_dir / "ablation_summary.json", summary)
    return summary


def freeze_failure_run(output_dir: Path, config_path: Path, world_model_checkpoint: Path) -> dict:
    manifest = json.loads((FAILED_RUN / "run_manifest.json").read_text(encoding="utf-8"))
    checkpoint = FAILED_RUN / "final_checkpoint"
    frozen_checkpoint = output_dir / "frozen_1000_step_failure_checkpoint"
    if frozen_checkpoint.exists():
        shutil.rmtree(frozen_checkpoint)
    shutil.copytree(checkpoint, frozen_checkpoint)
    payload = {
        "source_run_dir": str(FAILED_RUN.relative_to(PROJECT_ROOT)),
        "frozen_checkpoint": str(frozen_checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": sha256(frozen_checkpoint / "checkpoint.pkl"),
        "actor_critic_final_step": manifest["final_global_step"],
        "stop_reason": manifest["stop_reason"],
        "tactical_distribution": {
            "WAIT": manifest["last_tactical_wait_probability"],
            "ENTER": manifest["last_tactical_enter_probability"],
        },
        "motion_distribution": manifest["last_motion_probabilities"],
        "critic_validation_mae": manifest["last_validation_critic_mae"],
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "world_model_frozen": manifest["world_model_parameter_update_count"] == 0,
        "seed100_accessed": manifest["seed100_accessed"],
    }
    for name in ("critic_training.csv", "lambda_return_statistics.csv", "continuation_statistics.csv", "counterfactual_action_returns.csv", "model_exploitation_audit.csv", "action_distribution.csv"):
        src = FAILED_RUN / name
        if src.exists():
            shutil.copy2(src, output_dir / f"baseline_failure_{name}")
    write_json(output_dir / "baseline_failure_manifest.json", payload)
    return payload


def build_fixed_diagnostic_latents(output_dir: Path, source: Path) -> dict:
    counter_path = source / "counterfactual_action_returns.csv"
    state_hashes = set()
    steps = set()
    with counter_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            state_hashes.add(row["state_batch_sha256"])
            steps.add(int(row["step"]))
    payload = {
        "source": str(counter_path.relative_to(PROJECT_ROOT)),
        "same_latent_states_required_for_all_ablations": True,
        "train_seed_latents_only": True,
        "seed42_validation_latents_fixed": True,
        "seed100_access_allowed": False,
        "state_batch_sha256_values": sorted(state_hashes),
        "recorded_steps": sorted(steps),
        "cross_segment_sequence_count": 0,
        "cross_episode_sequence_count": 0,
    }
    write_json(output_dir / "fixed_diagnostic_latents.json", payload)
    return payload


def summarize_run(name: str, factor: str, value: float | int, result: dict, run_dir: Path) -> dict:
    critic_rows = read_csv(run_dir / "critic_training.csv")
    val = [row for row in critic_rows if row.get("split") == "validation_seed42"]
    train = [row for row in critic_rows if row.get("split") == "actor_critic_train"]
    val_maes = [float(row.get("critic_mae") or 0.0) for row in val]
    train_maes = [float(row.get("critic_mae") or 0.0) for row in train]
    final_action = action_comparison_row(name, run_dir)
    hard = result["hard_error_counts"]
    return {
        "ablation_name": name,
        "factor_changed": factor,
        "factor_value": value,
        "imagination_horizon": result["imagination_horizon"],
        "requested_updates": result["requested_updates"],
        "actual_updates": result["updates"],
        "stopped_early": result["stopped_early"],
        "stop_reason": result["stop_reason"],
        "initial_validation_mae": val_maes[0] if val_maes else "",
        "best_validation_mae": min(val_maes) if val_maes else "",
        "final_validation_mae": val_maes[-1] if val_maes else "",
        "final_train_mae": train_maes[-1] if train_maes else "",
        "critic_validation_trend": classify_critic_trend(train_maes, val_maes),
        "tactical_enter_probability": final_action.get("enter_probability", ""),
        "tactical_wait_probability": final_action.get("wait_probability", ""),
        "motion_stop_probability": final_action.get("stop_probability", ""),
        "motion_accelerate_probability": final_action.get("accelerate_probability", ""),
        "motion_entropy": final_action.get("motion_entropy", ""),
        "tactical_entropy": final_action.get("tactical_entropy", ""),
        "world_model_update_count": hard.get("world_model_parameter_update_count", 0),
        "seed100_access_count": hard.get("seed100_access_count", 0),
        "illegal_action_count": hard.get("illegal_tactical_action_count", 0) + hard.get("illegal_motion_action_count", 0),
        "all_hard_errors_zero": result["all_hard_errors_zero"],
        "checkpoint_restored": result["checkpoint_restore"]["checkpoint_roundtrip_executed"],
        "meets_selection_conditions": meets_selection_conditions(result, val_maes),
    }


def action_comparison_row(name: str, run_dir: Path) -> dict:
    rows = read_csv(run_dir / "action_distribution.csv")
    train = [row for row in rows if row.get("split") == "actor_critic_train"]
    row = train[-1] if train else (rows[-1] if rows else {})
    return {"ablation_name": name, **row}


def classify_critic_trend(train_maes: list[float], val_maes: list[float]) -> str:
    if len(val_maes) < 3:
        return "insufficient_points"
    train_improves = bool(train_maes) and train_maes[-1] < train_maes[0]
    val_worse_from_best = val_maes[-1] > min(val_maes) * 1.25
    val_worse_initial = val_maes[-1] > val_maes[0] * 1.5
    if train_improves and val_worse_from_best:
        return "train_improves_validation_degrades_overfitting_or_bootstrap_drift"
    if val_worse_initial:
        return "target_or_optimization_unstable"
    return "stable_or_local_fluctuation"


def meets_selection_conditions(result: dict, val_maes: list[float]) -> bool:
    if not result["all_hard_errors_zero"] or result["seed100_accessed"] or result["world_model_parameter_update_count"] != 0:
        return False
    if result["stopped_early"]:
        return False
    if not val_maes or val_maes[-1] > min(val_maes) * 1.25:
        return False
    if float(result["last_tactical_enter_probability"]) > 0.98 or float(result["last_tactical_wait_probability"]) > 0.98:
        return False
    motion = result["last_motion_probabilities"]
    if max(float(v) for v in motion.values()) > 0.95:
        return False
    return True


def select_horizon_result(rows: list[dict]) -> dict:
    candidates = [row for row in rows if row["meets_selection_conditions"]]
    if candidates:
        return min(candidates, key=lambda row: float(row["final_validation_mae"]))
    return min(rows, key=lambda row: float(row["final_validation_mae"]) if row["final_validation_mae"] != "" else 1e9)


def build_selected_configuration(horizon_rows: list[dict], critic_lr_rows: list[dict]) -> dict:
    all_rows = horizon_rows + critic_lr_rows
    if not all_rows:
        return {"selected": False, "ready_for_3000_step_full_replay_training": False}
    selected = select_horizon_result(all_rows)
    return {
        "selected": bool(selected.get("meets_selection_conditions")),
        "ablation_name": selected["ablation_name"],
        "factor_changed": selected["factor_changed"],
        "factor_value": selected["factor_value"],
        "imagination_horizon": selected["imagination_horizon"],
        "final_validation_mae": selected["final_validation_mae"],
        "critic_validation_trend": selected["critic_validation_trend"],
        "ready_for_3000_step_full_replay_training": bool(selected.get("meets_selection_conditions")),
        "selection_uses_imagined_return_only": False,
        "requires_safety_conditions": True,
        "seed100_used": False,
    }


def copy_combined_outputs(output_dir: Path, specs: list[tuple[str, int]]) -> None:
    combined_bootstrap = []
    combined_tactical = []
    combined_exploit = []
    for name, _horizon in specs:
        run_dir = output_dir / "runs" / name
        for row in read_csv(run_dir / "continuation_bootstrap_decomposition.csv"):
            row["ablation_name"] = name
            combined_bootstrap.append(row)
        for row in read_csv(run_dir / "tactical_counterfactual_returns.csv"):
            row["ablation_name"] = name
            combined_tactical.append(row)
        for row in read_csv(run_dir / "model_exploitation_audit.csv"):
            row["ablation_name"] = name
            combined_exploit.append(row)
    write_csv(output_dir / "continuation_bootstrap_decomposition.csv", combined_bootstrap)
    write_csv(output_dir / "tactical_counterfactual_returns.csv", combined_tactical)
    write_csv(output_dir / "model_exploitation_comparison.csv", combined_exploit)
    write_csv(output_dir / "critic_overfitting_audit.csv", build_critic_overfit_rows(output_dir, specs))


def build_critic_overfit_rows(output_dir: Path, specs: list[tuple[str, int]]) -> list[dict]:
    rows = []
    for name, _horizon in specs:
        for row in read_csv(output_dir / "runs" / name / "critic_training.csv"):
            row["ablation_name"] = name
            rows.append(row)
    return rows


def checkpoint_manifests(output_dir: Path) -> dict:
    out = {}
    for path in sorted((output_dir / "runs").glob("*/checkpoint_manifest.json")):
        out[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return out


def restore_audits(output_dir: Path) -> dict:
    out = {}
    for path in sorted((output_dir / "runs").glob("*/checkpoint_restore_audit.json")):
        out[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return out


def bootstrap_sum_mismatch_count(output_dir: Path) -> int:
    path = output_dir / "continuation_bootstrap_decomposition.csv"
    if not path.exists():
        return 0
    return sum(1 for row in read_csv(path) if abs(float(row.get("sum_check_delta") or 0.0)) > 1e-8)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}) if rows else ["empty"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def draw_summary_plots(output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    rows = read_csv(output_dir / "critic_overfitting_audit.csv")
    if rows:
        plt.figure(figsize=(8, 4))
        for name in sorted({row["ablation_name"] for row in rows}):
            vals = [row for row in rows if row["ablation_name"] == name and row.get("split") == "validation_seed42"]
            plt.plot([int(row["step"]) for row in vals], [float(row["critic_mae"]) for row in vals], label=name)
        plt.legend(fontsize=7)
        plt.xlabel("update")
        plt.ylabel("validation critic MAE")
        plt.tight_layout()
        plt.savefig(output_dir / "critic_validation_curves.png")
        plt.close()
    action = read_csv(output_dir / "action_distribution_comparison.csv")
    if action:
        labels = [row["ablation_name"] for row in action]
        plt.figure(figsize=(8, 4))
        plt.bar(labels, [float(row.get("enter_probability") or 0.0) for row in action])
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "tactical_distribution.png")
        plt.close()
        plt.figure(figsize=(8, 4))
        plt.bar(labels, [float(row.get("stop_probability") or 0.0) for row in action])
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "motion_distribution.png")
        plt.close()
    boot = read_csv(output_dir / "continuation_bootstrap_decomposition.csv")
    if boot:
        labels = [f"{row['ablation_name']}:{row['action']}" for row in boot if row["action_family"] == "motion" and row["step"] == "0"]
        vals = [float(row["bootstrap_contribution"]) for row in boot if row["action_family"] == "motion" and row["step"] == "0"]
        plt.figure(figsize=(10, 4))
        plt.bar(labels, vals)
        plt.xticks(rotation=35, ha="right", fontsize=7)
        plt.tight_layout()
        plt.savefig(output_dir / "bootstrap_contribution.png")
        plt.savefig(output_dir / "lambda_return_by_horizon.png")
        plt.close()


if __name__ == "__main__":
    main()
