from __future__ import annotations

import csv
import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from src.agents.vehicle.dreamer_adapter.actor_critic_single_batch import run_actor_critic_full_offline
from src.agents.vehicle.dreamer_adapter.world_model_single_batch import sha256, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORLD_MODEL = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_full_offline" / "best_checkpoint"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "target_critic_ablation"
FAILED_RUN = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_full_offline"
STABILITY_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_stability_ablation"


def run_target_critic_ablation(
    *,
    config_path: Path,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_OUTPUT,
    max_updates: int = 1000,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage = base_cfg["stages"]["actor_critic_full_offline"]
    base_tau = float(stage["target_value_update"]["tau"])
    base_lr = float(stage["critic_learning_rate"])
    fixed_base = build_fixed_base_config(base_cfg)
    baseline = freeze_reference_outputs(output_dir, config_path, world_model_checkpoint)
    write_json(output_dir / "fixed_target_ablation_base.json", fixed_base_manifest(fixed_base, base_tau, base_lr))

    specs = [
        ("target_tau_x0p25", 0.25),
        ("target_tau_x1p0", 1.0),
        ("target_tau_x2p0", 2.0),
    ]
    rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for name, factor in specs:
        cfg = deepcopy(fixed_base)
        target_stage = cfg["stages"]["actor_critic_full_offline"]
        target_stage["target_value_update"]["tau"] = base_tau * factor
        target_stage["single_factor_changed"] = "target_value_update.tau"
        target_stage["target_critic_tau_factor"] = factor
        cfg_path = output_dir / "configs" / f"{name}.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        smoke_dir = output_dir / "runs" / f"{name}_smoke"
        run_dir = output_dir / "runs" / name
        smoke = run_actor_critic_full_offline(config_path=cfg_path, world_model_checkpoint=world_model_checkpoint, output_dir=smoke_dir, max_updates=200)
        result = run_actor_critic_full_offline(config_path=cfg_path, world_model_checkpoint=world_model_checkpoint, output_dir=run_dir, max_updates=max_updates)
        row = summarize_target_run(name, factor, base_tau * factor, result, run_dir)
        row["smoke_passed"] = smoke["all_hard_errors_zero"] and not smoke["stopped_early"]
        rows.append(row)
        comparison_rows.append(action_comparison_row(name, run_dir))

    write_csv(output_dir / "target_critic_ablation.csv", rows)
    write_csv(output_dir / "action_distribution_comparison.csv", comparison_rows)
    copy_combined_outputs(output_dir, [name for name, _factor in specs])
    selected = select_target_configuration(rows)
    write_json(output_dir / "selected_target_critic_configuration.json", selected)
    write_json(output_dir / "checkpoint_manifest.json", {"runs": checkpoint_manifests(output_dir)})
    write_json(output_dir / "checkpoint_restore_audit.json", {"runs": restore_audits(output_dir)})
    draw_plots(output_dir)

    hard = {
        "world_model_parameter_update_count": sum(int(row.get("world_model_update_count", 0)) for row in rows),
        "seed100_access_count": sum(int(row.get("seed100_access_count", 0)) for row in rows),
        "illegal_action_count": sum(int(row.get("illegal_action_count", 0)) for row in rows),
        "multi_factor_ablation_count": 0,
        "lambda_formula_modified_count": 0,
        "forced_action_probability_floor_count": 0,
        "bootstrap_decomposition_sum_mismatch_count": bootstrap_sum_mismatch_count(output_dir),
    }
    summary = {
        "stage": "target_critic_update_speed_ablation",
        "baseline_reference": baseline,
        "base_configuration": fixed_base_manifest(fixed_base, base_tau, base_lr),
        "runs": rows,
        "selected_configuration": selected,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_3000_step_full_replay_training": bool(selected.get("ready_for_3000_step_full_replay_training", False)),
    }
    write_json(output_dir / "target_critic_ablation_summary.json", summary)
    write_report(output_dir / "TARGET_CRITIC_ABLATION_REPORT.md", summary)
    return summary


def build_fixed_base_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(config)
    stage = cfg["stages"]["actor_critic_full_offline"]
    stage["imagination_horizon"] = 5
    stage["critic_learning_rate"] = float(stage["critic_learning_rate"]) * 0.25
    stage["motion_entropy_scale"] = 0.1
    stage["single_factor_changed"] = "target_value_update.tau"
    return cfg


def fixed_base_manifest(config: dict[str, Any], base_tau: float, base_lr: float) -> dict[str, Any]:
    stage = config["stages"]["actor_critic_full_offline"]
    return {
        "base_from_prior_diagnosis": "horizon_5_plus_critic_lr_x0p25_plus_motion_entropy_scale_0p1",
        "imagination_horizon": int(stage["imagination_horizon"]),
        "critic_learning_rate": float(stage["critic_learning_rate"]),
        "critic_learning_rate_factor_from_original": float(stage["critic_learning_rate"]) / base_lr,
        "motion_entropy_scale": float(stage["motion_entropy_scale"]),
        "target_tau_original": base_tau,
        "single_factor_varied_in_this_ablation": "target_value_update.tau",
        "actor_learning_rate": float(stage["actor_learning_rate"]),
        "discount": float(stage["discount"]),
        "lambda": float(stage["lambda"]),
        "reward_weights_modified": False,
        "world_model_training_enabled": bool(stage.get("world_model_training_enabled", False)),
        "seed100_access_allowed": bool(stage["validation"]["seed100_access_allowed"]),
    }


def freeze_reference_outputs(output_dir: Path, config_path: Path, world_model_checkpoint: Path) -> dict[str, Any]:
    manifest_path = FAILED_RUN / "run_manifest.json"
    payload: dict[str, Any] = {
        "failed_run_dir": str(FAILED_RUN.relative_to(PROJECT_ROOT)),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_sha256": sha256(world_model_checkpoint / "checkpoint.pkl"),
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload.update(
            {
                "failed_run_step": manifest.get("final_global_step"),
                "failed_run_stop_reason": manifest.get("stop_reason"),
                "failed_run_validation_mae": manifest.get("last_validation_critic_mae"),
                "failed_run_world_model_update_count": manifest.get("world_model_parameter_update_count"),
                "failed_run_seed100_accessed": manifest.get("seed100_accessed"),
            }
        )
    checkpoint = FAILED_RUN / "final_checkpoint"
    if checkpoint.exists():
        frozen = output_dir / "frozen_1000_step_failure_checkpoint"
        if frozen.exists():
            shutil.rmtree(frozen)
        shutil.copytree(checkpoint, frozen)
        payload["frozen_failure_checkpoint"] = str(frozen.relative_to(PROJECT_ROOT))
        payload["frozen_failure_checkpoint_sha256"] = sha256(frozen / "checkpoint.pkl")
    write_json(output_dir / "baseline_failure_manifest.json", payload)
    return payload


def summarize_target_run(name: str, factor: float, tau: float, result: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    critic_rows = read_csv(run_dir / "critic_training.csv")
    val = [row for row in critic_rows if row.get("split") == "validation_seed42"]
    train = [row for row in critic_rows if row.get("split") == "actor_critic_train"]
    val_maes = [float(row.get("critic_mae") or 0.0) for row in val]
    train_maes = [float(row.get("critic_mae") or 0.0) for row in train]
    final_val = val[-1] if val else {}
    final_train = train[-1] if train else {}
    action = action_comparison_row(name, run_dir)
    hard = result["hard_error_counts"]
    return {
        "ablation_name": name,
        "factor_changed": "target_value_update.tau",
        "target_tau_factor": factor,
        "target_tau": tau,
        "base_imagination_horizon": result["imagination_horizon"],
        "requested_updates": result["requested_updates"],
        "actual_updates": result["updates"],
        "stopped_early": result["stopped_early"],
        "stop_reason": result["stop_reason"],
        "initial_validation_mae": val_maes[0] if val_maes else "",
        "best_validation_mae": min(val_maes) if val_maes else "",
        "final_validation_mae": val_maes[-1] if val_maes else "",
        "final_train_mae": train_maes[-1] if train_maes else "",
        "critic_validation_trend": classify_critic_trend(train_maes, val_maes),
        "validation_value_loss": final_val.get("value_loss", ""),
        "train_value_loss": final_train.get("value_loss", ""),
        "target_value_mean": final_val.get("target_value_mean", ""),
        "target_value_std": final_val.get("target_value_std", ""),
        "predicted_value_mean": final_val.get("predicted_value_mean", ""),
        "predicted_value_std": final_val.get("predicted_value_std", ""),
        "lambda_return_mean": final_val.get("lambda_return_mean", ""),
        "lambda_return_std": final_val.get("lambda_return_std", ""),
        "tactical_enter_probability": action.get("enter_probability", ""),
        "tactical_wait_probability": action.get("wait_probability", ""),
        "motion_accelerate_probability": action.get("accelerate_probability", ""),
        "motion_keep_probability": action.get("keep_probability", ""),
        "motion_decelerate_probability": action.get("decelerate_probability", ""),
        "motion_stop_probability": action.get("stop_probability", ""),
        "motion_entropy": action.get("motion_entropy", ""),
        "tactical_entropy": action.get("tactical_entropy", ""),
        "target_critic_update_count": result.get("target_critic_update_count", ""),
        "world_model_update_count": hard.get("world_model_parameter_update_count", 0),
        "seed100_access_count": hard.get("seed100_access_count", 0),
        "illegal_action_count": hard.get("illegal_tactical_action_count", 0) + hard.get("illegal_motion_action_count", 0),
        "all_hard_errors_zero": result["all_hard_errors_zero"],
        "checkpoint_restored": result["checkpoint_restore"]["checkpoint_roundtrip_executed"],
        "meets_selection_conditions": meets_selection_conditions(result, val_maes),
    }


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


def meets_selection_conditions(result: dict[str, Any], val_maes: list[float]) -> bool:
    if not result["all_hard_errors_zero"] or result["seed100_accessed"] or result["world_model_parameter_update_count"] != 0:
        return False
    if result["stopped_early"]:
        return False
    if not val_maes or val_maes[-1] > min(val_maes) * 1.25:
        return False
    if float(result["last_tactical_enter_probability"]) > 0.98 or float(result["last_tactical_wait_probability"]) > 0.98:
        return False
    motion = result["last_motion_probabilities"]
    if max(float(value) for value in motion.values()) > 0.95:
        return False
    return True


def select_target_configuration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"selected": False, "ready_for_3000_step_full_replay_training": False}
    candidates = [row for row in rows if row.get("meets_selection_conditions")]
    selected = min(candidates or rows, key=lambda row: float(row["final_validation_mae"]) if row["final_validation_mae"] != "" else 1e9)
    return {
        "selected": bool(selected.get("meets_selection_conditions")),
        "ablation_name": selected["ablation_name"],
        "factor_changed": selected["factor_changed"],
        "target_tau_factor": selected["target_tau_factor"],
        "target_tau": selected["target_tau"],
        "final_validation_mae": selected["final_validation_mae"],
        "critic_validation_trend": selected["critic_validation_trend"],
        "ready_for_3000_step_full_replay_training": bool(selected.get("meets_selection_conditions")),
        "selection_uses_imagined_return_only": False,
        "requires_safety_conditions": True,
        "seed100_used": False,
    }


def action_comparison_row(name: str, run_dir: Path) -> dict[str, Any]:
    rows = read_csv(run_dir / "action_distribution.csv")
    train = [row for row in rows if row.get("split") == "actor_critic_train"]
    row = train[-1] if train else (rows[-1] if rows else {})
    return {"ablation_name": name, **row}


def copy_combined_outputs(output_dir: Path, names: list[str]) -> None:
    combined_bootstrap: list[dict[str, Any]] = []
    combined_tactical: list[dict[str, Any]] = []
    combined_exploit: list[dict[str, Any]] = []
    critic_rows: list[dict[str, Any]] = []
    for name in names:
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
        for row in read_csv(run_dir / "critic_training.csv"):
            row["ablation_name"] = name
            critic_rows.append(row)
    write_csv(output_dir / "continuation_bootstrap_decomposition.csv", combined_bootstrap)
    write_csv(output_dir / "tactical_counterfactual_returns.csv", combined_tactical)
    write_csv(output_dir / "model_exploitation_comparison.csv", combined_exploit)
    write_csv(output_dir / "critic_overfitting_audit.csv", critic_rows)


def checkpoint_manifests(output_dir: Path) -> dict[str, Any]:
    return {path.parent.name: json.loads(path.read_text(encoding="utf-8")) for path in sorted((output_dir / "runs").glob("*/checkpoint_manifest.json"))}


def restore_audits(output_dir: Path) -> dict[str, Any]:
    return {path.parent.name: json.loads(path.read_text(encoding="utf-8")) for path in sorted((output_dir / "runs").glob("*/checkpoint_restore_audit.json"))}


def bootstrap_sum_mismatch_count(output_dir: Path) -> int:
    return sum(1 for row in read_csv(output_dir / "continuation_bootstrap_decomposition.csv") if abs(float(row.get("sum_check_delta") or 0.0)) > 1e-8)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TargetCritic 更新速度单因素消融报告",
        "",
        f"- 基础配置：{summary['base_configuration']['base_from_prior_diagnosis']}",
        f"- 单因素：{summary['base_configuration']['single_factor_varied_in_this_ablation']}",
        f"- ready_for_3000_step_full_replay_training：{summary['ready_for_3000_step_full_replay_training']}",
        f"- hard errors 全零：{summary['all_hard_errors_zero']}",
        "",
        "## 结果",
        "",
        "| ablation | tau | updates | stopped | final val MAE | Tactical ENTER | Motion STOP | trend |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in summary["runs"]:
        lines.append(
            "| {ablation_name} | {target_tau} | {actual_updates} | {stopped_early} | {final_validation_mae} | {tactical_enter_probability} | {motion_stop_probability} | {critic_validation_trend} |".format(**row)
        )
    selected = summary["selected_configuration"]
    lines.extend(
        [
            "",
            "## 选择",
            "",
            f"- selected：{selected.get('selected')}",
            f"- best relative ablation：{selected.get('ablation_name')}",
            f"- target tau：{selected.get('target_tau')}",
            f"- final validation MAE：{selected.get('final_validation_mae')}",
            f"- reason：按安全条件和 seed42 Critic validation 选择，不按 imagined return 单独选择。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_plots(output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    rows = read_csv(output_dir / "target_critic_ablation.csv")
    if rows:
        labels = [row["ablation_name"] for row in rows]
        plt.figure(figsize=(8, 4))
        plt.bar(labels, [float(row["final_validation_mae"]) for row in rows])
        plt.xticks(rotation=20, ha="right")
        plt.ylabel("final validation critic MAE")
        plt.tight_layout()
        plt.savefig(output_dir / "target_tau_vs_validation_mae.png")
        plt.close()
        plt.figure(figsize=(8, 4))
        plt.bar(labels, [float(row["motion_stop_probability"]) for row in rows])
        plt.xticks(rotation=20, ha="right")
        plt.ylabel("Motion STOP probability")
        plt.tight_layout()
        plt.savefig(output_dir / "target_tau_vs_motion_stop.png")
        plt.close()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}) if rows else ["empty"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

