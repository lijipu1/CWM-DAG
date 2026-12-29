from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from src.agents.vehicle.dreamer_adapter.actor_critic_single_batch import run_actor_critic_full_offline
from src.agents.vehicle.dreamer_adapter.world_model_single_batch import sha256, write_json
from src.evaluation.actor_training_supervision import supervise_actor_training


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORLD_MODEL = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_full_offline" / "best_checkpoint"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_full_retry_tau0025"
TARGET_ABLATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "target_critic_ablation"


def run_actor_critic_full_retry_tau0025(
    *,
    config_path: Path,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_OUTPUT,
    max_updates: int = 3000,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_config = build_retry_config(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    retry_config_path = output_dir / "retry_tau0025_config.yaml"
    retry_config_path.write_text(yaml.safe_dump(fixed_config, sort_keys=False), encoding="utf-8")
    run_manifest = {
        "stage": "M8C-2.7_guarded_full_replay_actor_critic_retry_tau0025",
        "base_config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "retry_config_path": str(retry_config_path.relative_to(PROJECT_ROOT)),
        "retry_config_sha256": sha256(retry_config_path),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_sha256": sha256(world_model_checkpoint / "checkpoint.pkl"),
        "does_not_cover_prior_failed_run": True,
        "does_not_cover_target_critic_ablation": True,
        "seed100_access_allowed": False,
        "max_updates": max_updates,
    }
    write_json(output_dir / "retry_run_manifest.json", run_manifest)

    smoke = run_actor_critic_full_offline(
        config_path=retry_config_path,
        world_model_checkpoint=world_model_checkpoint,
        output_dir=output_dir,
        max_updates=200,
    )
    smoke_passed = bool(smoke["all_hard_errors_zero"] and not smoke["stopped_early"] and smoke["world_model_parameter_update_count"] == 0 and not smoke["seed100_accessed"])
    if not smoke_passed:
        summary = {
            "stage": run_manifest["stage"],
            "smoke_passed": False,
            "full_run_executed": False,
            "smoke_result": smoke,
            "stop_reason": "smoke_failed",
            "ready_for_sumo_short_online_policy_smoke_test": False,
        }
        write_json(output_dir / "retry_summary.json", summary)
        write_report(output_dir / "RETRY_TAU0025_REPORT.md", summary)
        return summary

    full = run_actor_critic_full_offline(
        config_path=retry_config_path,
        world_model_checkpoint=world_model_checkpoint,
        output_dir=output_dir,
        max_updates=max_updates,
    )
    supervision = supervise_actor_training(
        run_dir=output_dir,
        output_dir=output_dir / "supervision",
        ablation_dir=TARGET_ABLATION_DIR if TARGET_ABLATION_DIR.exists() else None,
    )
    summary = build_retry_summary(smoke=smoke, full=full, supervision=supervision, output_dir=output_dir)
    write_json(output_dir / "retry_summary.json", summary)
    write_report(output_dir / "RETRY_TAU0025_REPORT.md", summary)
    return summary


def build_retry_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(config)
    stage = cfg["stages"]["actor_critic_full_offline"]
    original_critic_lr = float(stage["critic_learning_rate"])
    stage["imagination_horizon"] = 5
    stage["critic_learning_rate"] = original_critic_lr * 0.25
    stage["target_value_update"]["tau"] = 0.0025
    stage["motion_entropy_scale"] = 0.1
    stage["single_factor_source"] = "M8C-2.5_and_M8C-2.6_validated_guarded_retry"
    stage["actor_training_enabled"] = True
    stage["critic_training_enabled"] = True
    stage["world_model_training_enabled"] = False
    stage["validation"]["seed100_access_allowed"] = False
    stage["stage_c_max_updates"] = 10000
    return cfg


def build_retry_summary(*, smoke: dict[str, Any], full: dict[str, Any], supervision: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    critic_rows = read_csv(output_dir / "critic_training.csv")
    action_rows = read_csv(output_dir / "action_distribution.csv")
    cont_rows = read_csv(output_dir / "continuation_statistics.csv")
    val_rows = [row for row in critic_rows if row.get("split") == "validation_seed42"]
    train_rows = [row for row in critic_rows if row.get("split") == "actor_critic_train"]
    action_train = [row for row in action_rows if row.get("split") == "actor_critic_train"]
    val_maes = [float(row["critic_mae"]) for row in val_rows if row.get("critic_mae") != ""]
    best_val = min(val_maes) if val_maes else None
    best_step = next((int(row["step"]) for row in val_rows if val_maes and float(row["critic_mae"]) == best_val), "")
    final_val = val_rows[-1] if val_rows else {}
    final_train = train_rows[-1] if train_rows else {}
    final_action = action_train[-1] if action_train else (action_rows[-1] if action_rows else {})
    final_cont = ([row for row in cont_rows if row.get("split") == "validation_seed42"] or cont_rows or [{}])[-1]
    hard = dict(full["hard_error_counts"])
    hard.update(
        {
            "world_model_parameter_update_count": full["world_model_parameter_update_count"],
            "seed100_access_count": int(bool(full["seed100_accessed"])),
        }
    )
    best_safe_exists = (output_dir / "best_safe_checkpoint" / "checkpoint.pkl").exists()
    return {
        "stage": "M8C-2.7_guarded_full_replay_actor_critic_retry_tau0025",
        "smoke_passed": True,
        "smoke_updates": smoke["updates"],
        "full_run_executed": True,
        "requested_updates": full["requested_updates"],
        "actual_updates": full["updates"],
        "stopped_early": full["stopped_early"],
        "stop_reason": full["stop_reason"],
        "best_validation_mae": best_val,
        "best_validation_step": best_step,
        "final_validation_mae": float(final_val["critic_mae"]) if final_val.get("critic_mae") else "",
        "final_validation_value_loss": float(final_val["value_loss"]) if final_val.get("value_loss") else "",
        "final_train_mae": float(final_train["critic_mae"]) if final_train.get("critic_mae") else "",
        "final_online_target_critic_distance": float(final_val["online_target_critic_distance"]) if final_val.get("online_target_critic_distance") else "",
        "final_target_update_norm": float(final_train["target_update_norm"]) if final_train.get("target_update_norm") else "",
        "tactical_wait_probability": float(final_action["wait_probability"]) if final_action.get("wait_probability") else "",
        "tactical_enter_probability": float(final_action["enter_probability"]) if final_action.get("enter_probability") else "",
        "motion_accelerate_probability": float(final_action["accelerate_probability"]) if final_action.get("accelerate_probability") else "",
        "motion_keep_probability": float(final_action["keep_probability"]) if final_action.get("keep_probability") else "",
        "motion_decelerate_probability": float(final_action["decelerate_probability"]) if final_action.get("decelerate_probability") else "",
        "motion_stop_probability": float(final_action["stop_probability"]) if final_action.get("stop_probability") else "",
        "tactical_entropy": float(final_action["tactical_entropy"]) if final_action.get("tactical_entropy") else "",
        "motion_entropy": float(final_action["motion_entropy"]) if final_action.get("motion_entropy") else "",
        "continuation_gt_0p90_ratio": float(final_cont["continuation_gt_0p90_ratio"]) if final_cont.get("continuation_gt_0p90_ratio") else "",
        "continuation_gt_0p95_ratio": float(final_cont["continuation_gt_0p95_ratio"]) if final_cont.get("continuation_gt_0p95_ratio") else "",
        "continuation_gt_0p99_ratio": float(final_cont["continuation_gt_0p99_ratio"]) if final_cont.get("continuation_gt_0p99_ratio") else "",
        "checkpoint_restore": full["checkpoint_restore"],
        "best_safe_checkpoint_exists": best_safe_exists,
        "best_safe_step": full["best_safe_step"],
        "world_model_parameter_update_count": full["world_model_parameter_update_count"],
        "seed100_accessed": full["seed100_accessed"],
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(int(value) == 0 for value in hard.values()),
        "supervision_summary": supervision,
        "ready_for_sumo_short_online_policy_smoke_test": bool(full["ready_for_sumo_short_online_policy_smoke_test"]),
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# M8C-2.7 受监督 full Replay Actor-Critic retry 报告",
        "",
        f"- smoke passed：{summary['smoke_passed']}",
        f"- actual updates：{summary.get('actual_updates', '')}",
        f"- stopped early：{summary.get('stopped_early', '')}",
        f"- stop reason：{summary.get('stop_reason', '')}",
        f"- best validation MAE：{summary.get('best_validation_mae', '')} at step {summary.get('best_validation_step', '')}",
        f"- final validation MAE：{summary.get('final_validation_mae', '')}",
        f"- online-target Critic distance：{summary.get('final_online_target_critic_distance', '')}",
        f"- target update norm：{summary.get('final_target_update_norm', '')}",
        f"- Tactical WAIT/ENTER：{summary.get('tactical_wait_probability', '')} / {summary.get('tactical_enter_probability', '')}",
        f"- Motion ACC/KEEP/DEC/STOP：{summary.get('motion_accelerate_probability', '')} / {summary.get('motion_keep_probability', '')} / {summary.get('motion_decelerate_probability', '')} / {summary.get('motion_stop_probability', '')}",
        f"- continuation >0.99 ratio：{summary.get('continuation_gt_0p99_ratio', '')}",
        f"- best safe checkpoint exists：{summary.get('best_safe_checkpoint_exists', '')}",
        f"- world model update count：{summary.get('world_model_parameter_update_count', '')}",
        f"- seed100 accessed：{summary.get('seed100_accessed', '')}",
        f"- hard errors zero：{summary.get('all_hard_errors_zero', '')}",
        f"- ready for SUMO short online policy smoke test：{summary.get('ready_for_sumo_short_online_policy_smoke_test', '')}",
        "",
        "本报告只说明离线 imagined Actor-Critic retry 的稳定性，不代表真实 SUMO 在线控制性能。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    import csv

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

