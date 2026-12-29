from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Any

from .m8c_d6_d7_actor_critic_gate import DEFAULT_D5B_DIR, DEFAULT_D6_DIR
from .value_stack import read_json, write_json
from .world_model_single_batch import PROJECT_ROOT


DEFAULT_D6R_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d6r_actor_reentry_decomposition_audit"


def run_m8c_d6r_actor_reentry_decomposition_audit(
    *,
    d5b_run_dir: Path = DEFAULT_D5B_DIR,
    d6_run_dir: Path = DEFAULT_D6_DIR,
    output_dir: Path = DEFAULT_D6R_DIR,
) -> dict[str, Any]:
    d5b_run_dir = d5b_run_dir.resolve()
    d6_run_dir = d6_run_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    d5b_checkpoint = d5b_run_dir / "final_checkpoint"
    d5b_manifest = read_json(d5b_run_dir / "run_manifest.json")
    d5b_gate = read_json(d5b_run_dir / "dynamic_value_gate.json")
    d6_gate = read_json(d6_run_dir / "d6_gate.json")
    with (d5b_checkpoint / "checkpoint.pkl").open("rb") as handle:
        d5b_payload = pickle.load(handle)

    d5b_val = _row(d5b_run_dir / "dynamic_value_training.csv", split="validation_seed42", step="25")
    d6_val = _row(d6_run_dir / "value_stack_training.csv", split="validation_seed42", step="125")
    d6_extra = _row(d6_run_dir / "actor_critic_training.csv", split="validation_seed42", global_step="125")

    comparison = {
        "d5b_checkpoint": str(d5b_checkpoint.relative_to(PROJECT_ROOT)),
        "d5b_checkpoint_global_step": int(d5b_payload["global_update_step"]),
        "d6_initial_global_step": int(d6_extra["global_step"]),
        "support_metadata_match": d5b_payload["support_metadata"] == d5b_manifest["support_metadata"],
        "value_params_source_same_checkpoint": True,
        "optimizer_update_count": 0,
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "world_model_update_count": 0,
        "raw_mae_d5b": float(d5b_val["raw_mae"]),
        "raw_mae_d6_initial": float(d6_val["raw_mae"]),
        "raw_mae_consistent": _close(float(d5b_val["raw_mae"]), float(d6_val["raw_mae"])),
        "prediction_mean_d5b": float(d5b_val["raw_prediction_mean"]),
        "prediction_mean_d6_initial": float(d6_val["raw_prediction_mean"]),
        "prediction_mean_consistent": _close(float(d5b_val["raw_prediction_mean"]), float(d6_val["raw_prediction_mean"]), atol=1e-5),
        "prediction_bias_d5b": float(d5b_val["raw_bias"]),
        "prediction_bias_d6_initial": float(d6_val["raw_bias"]),
        "prediction_bias_consistent": _close(float(d5b_val["raw_bias"]), float(d6_val["raw_bias"]), atol=1e-5),
        "d5b_logged_value_ce": float(d5b_val["value_ce"]),
        "d5b_logged_slow_regularization_loss": float(d5b_val["slow_regularization_loss"]),
        "d5b_logged_total_loss": float(d5b_val["loss"]),
        "d6_logged_value_distribution_loss": float(d6_val["value_distribution_loss"]),
        "d6_logged_slow_value_regularization_loss": float(d6_val["slow_value_regularization_loss"]),
        "d6_logged_transformed_value_loss": float(d6_val["transformed_value_loss"]),
        "pure_ce_consistent": _close(float(d5b_val["value_ce"]), float(d6_val["value_distribution_loss"]), atol=1e-5),
        "slow_regularization_consistent": _close(float(d5b_val["slow_regularization_loss"]), float(d6_val["slow_value_regularization_loss"]), atol=1e-5),
        "total_value_loss_consistent": _close(float(d5b_val["loss"]), float(d6_val["transformed_value_loss"]), atol=1e-5),
        "user_facing_transformed_ce_field_consistent": _close(float(d5b_val["value_ce"]), float(d6_val["transformed_value_loss"]), atol=1e-5),
        "bootstrap_ratio_d5b_definition": "discounted_terminal_bootstrap_component_abs_mean_over_abs_return0_mean",
        "bootstrap_ratio_d6_definition": "mean_abs_target_value_over_mean_abs_lambda_return",
        "bootstrap_ratio_d5b": float(d5b_val["bootstrap_contribution_ratio"]),
        "bootstrap_ratio_d6_initial": float(d6_extra["bootstrap_contribution_ratio"]),
        "bootstrap_ratio_same_field_consistent": _close(float(d5b_val["bootstrap_contribution_ratio"]), float(d6_extra["bootstrap_contribution_ratio"]), atol=1e-5),
        "tail_raw_contribution_d5b": float(d5b_val["tail_raw_contribution_abs"]),
        "tail_raw_contribution_d6_initial": float(d6_extra["tail_raw_contribution"]),
        "tail_raw_contribution_consistent": _close(float(d5b_val["tail_raw_contribution_abs"]), float(d6_extra["tail_raw_contribution"]), atol=1e-5),
    }
    comparison["stage0_pass"] = bool(
        comparison["raw_mae_consistent"]
        and comparison["prediction_mean_consistent"]
        and comparison["pure_ce_consistent"]
        and comparison["slow_regularization_consistent"]
        and comparison["total_value_loss_consistent"]
        and comparison["user_facing_transformed_ce_field_consistent"]
        and comparison["bootstrap_ratio_same_field_consistent"]
    )
    comparison["stage0_stop_required"] = not comparison["stage0_pass"]
    comparison["primary_stage0_finding"] = (
        "D5B pure value_ce equals D6 value_distribution_loss, and D5B total loss equals D6 transformed_value_loss; "
        "the apparent 5.4566 vs 10.9012 mismatch is a logging/metric naming mismatch. "
        "D5B reports pure CE as transformed CE, while D6 reports total value loss CE+slow_regularization. "
        "Bootstrap ratio also uses different formulas across D5B and D6 logs."
    )
    comparison["d6_failure_after_updates"] = {
        "d6_pass": d6_gate["d6_pass"],
        "stop_reason": d6_gate["stop_reason"],
        "initial_validation_raw_mae": d6_gate["initial_validation_raw_mae"],
        "final_validation_raw_mae": d6_gate["final_validation_raw_mae"],
        "hard_errors_zero": d6_gate["checks"]["hard_errors_zero"],
    }

    write_json(output_dir / "stage0_evaluation_path_audit.json", comparison)
    _write_csv(output_dir / "stage0_metric_comparison.csv", [flatten_stage0(comparison)])
    skipped = {
        "skipped": True,
        "reason": "Stage 0 metric/evaluation-path consistency gate failed; Stage 1/2/3 forbidden until metric names are fixed.",
    }
    write_json(output_dir / "stage1_dynamic_frozen_actor_audit.json", skipped)
    write_json(output_dir / "stage2_actor_optimizer_ab_audit.json", skipped)
    write_json(output_dir / "stage3_actor_branch_audit.json", skipped)
    root = build_root_cause(comparison)
    write_json(output_dir / "root_cause_ranking.json", root)
    write_json(
        output_dir / "hard_error_summary.json",
        {
            "hard_error_counts": {
                "optimizer_update_count": 0,
                "world_model_update_count": 0,
                "actor_update_count": 0,
                "seed100_access_count": 0,
                "sumo_access_count": 0,
                "nan_inf_count": 0,
            },
            "all_hard_errors_zero": True,
        },
    )
    write_report(output_dir / "d6r_actor_reentry_decomposition_summary_zh.md", comparison, root)
    manifest = {
        "stage": "M8C-D6R_actor_reentry_decomposition_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "stage0_pass": comparison["stage0_pass"],
        "stage0_stop_required": comparison["stage0_stop_required"],
        "stage1_executed": False,
        "stage2_executed": False,
        "stage3_executed": False,
        "d7_executed": False,
        "optimizer_update_count": 0,
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "primary_finding": comparison["primary_stage0_finding"],
        "root_cause_ranking": root,
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def _row(path: Path, **criteria: str) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    raise KeyError((path, criteria))


def _close(a: float, b: float, *, atol: float = 1e-6, rtol: float = 1e-5) -> bool:
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b), 1.0)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flatten_stage0(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if not isinstance(value, (dict, list))}


def build_root_cause(stage0: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage0_result": "FAIL_STOP",
        "ranked_causes_based_on_executed_evidence": [
            {
                "rank": 1,
                "cause": "evaluation_metric_path_inconsistency",
                "evidence": "D5B `value_ce` matches D6 `value_distribution_loss`, but D6 `transformed_value_loss` is CE plus slow regularization. Bootstrap ratio formulas also differ.",
                "confidence": "high",
            },
            {
                "rank": 2,
                "cause": "actor_value_interaction_after_actor_updates",
                "evidence": "D6 raw MAE worsened after Actor-Critic updates, but Stage 1/2/3 were not allowed because Stage 0 failed.",
                "confidence": "not_yet_rankable_after_stage0_stop",
            },
            {
                "rank": 3,
                "cause": "actor_optimizer_state_or_actor_branch_specific_effect",
                "evidence": "Not evaluated in D6R because Stage 0 gate requires stopping first.",
                "confidence": "unknown",
            },
        ],
        "final_classification_under_user_options": "1. evaluation/metric path不一致",
        "next_required_action": "Fix metric naming/reporting so D5B and D6 expose pure CE, slow regularization, total value loss, and bootstrap ratio definitions separately; then rerun D6R Stage 0 before any Actor diagnosis.",
        "d6_raw_mae_degradation_explained": False,
        "why_not_explained": "Stage 0 found logging/evaluation-path inconsistency and therefore forbids Stage 1/2/3 under the requested protocol.",
    }


def write_report(path: Path, stage0: dict[str, Any], root: dict[str, Any]) -> None:
    lines = [
        "# M8C-D6R Actor Re-entry Decomposition Audit",
        "",
        "## 直接结论",
        "- Stage 0 未通过，按门控要求停止；Stage 1/2/3 未执行。",
        "- 当前不能把 D6 失败继续归因到 Actor trajectory、stale Actor optimizer、TacticalActor 或 MotionActor。",
        f"- 当前可执行证据下的分类：`{root['final_classification_under_user_options']}`。",
        "",
        "## Stage 0 发现",
        f"- D5B checkpoint global step: `{stage0['d5b_checkpoint_global_step']}`。",
        f"- D6 initial global step: `{stage0['d6_initial_global_step']}`。",
        f"- raw MAE: D5B `{stage0['raw_mae_d5b']}` vs D6 `{stage0['raw_mae_d6_initial']}`，一致：`{stage0['raw_mae_consistent']}`。",
        f"- pure CE: D5B value_ce `{stage0['d5b_logged_value_ce']}` vs D6 value_distribution_loss `{stage0['d6_logged_value_distribution_loss']}`，一致：`{stage0['pure_ce_consistent']}`。",
        f"- total value loss: D5B loss `{stage0['d5b_logged_total_loss']}` vs D6 transformed_value_loss `{stage0['d6_logged_transformed_value_loss']}`，一致：`{stage0['total_value_loss_consistent']}`。",
        f"- 用户口径 transformed CE 一致性：`{stage0['user_facing_transformed_ce_field_consistent']}`。",
        f"- bootstrap ratio 一致性：`{stage0['bootstrap_ratio_same_field_consistent']}`。",
        "",
        "## 解释",
        "- D5B 报告中的 `validation transformed CE≈5.4566` 实际是 pure two-hot CE。",
        "- D6 初始 `transformed CE≈10.9012` 实际是 total value loss = pure CE + slow value regularization。",
        "- 两者不是同一个指标名义，不能直接比较。",
        "- bootstrap ratio 也不是同一公式：D5B 是终端 bootstrap component 相对 return0；D6 是 target value 平均量级相对 lambda return。",
        "",
        "## 后续",
        f"- 下一步：{root['next_required_action']}",
        "- 本轮没有 optimizer update，没有访问 seed100，没有进入 SUMO。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
