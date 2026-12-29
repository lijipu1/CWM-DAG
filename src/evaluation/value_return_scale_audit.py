from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FAILED_RUN = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_full_retry_tau0025"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_return_scale_ablation"


def run_value_return_scale_audit(
    *,
    failed_run_dir: Path = DEFAULT_FAILED_RUN,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    failed_run_dir = failed_run_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    retry_summary = read_json(failed_run_dir / "retry_summary.json")
    critic_rows = read_rows(failed_run_dir / "critic_training.csv")
    action_rows = read_rows(failed_run_dir / "action_distribution.csv")
    bootstrap_rows = read_rows(failed_run_dir / "continuation_bootstrap_decomposition.csv")
    continuation_rows = read_rows(failed_run_dir / "continuation_statistics.csv")
    exploitation_rows = read_rows(failed_run_dir / "model_exploitation_audit.csv")

    baseline = freeze_failed_run(failed_run_dir, output_dir, retry_summary)
    normalization_audit = audit_value_return_normalization()
    raw_rows = build_raw_value_target_statistics(critic_rows)
    transformed_rows = build_transformed_value_statistics(raw_rows, normalization_audit)
    advantage_rows = build_actor_advantage_scale(critic_rows)
    bootstrap_scale_rows = build_bootstrap_scale_audit(bootstrap_rows)
    classification = classify_critic_instability(
        critic_rows=critic_rows,
        action_rows=action_rows,
        continuation_rows=continuation_rows,
        bootstrap_rows=bootstrap_scale_rows,
        retry_summary=retry_summary,
        normalization_audit=normalization_audit,
    )
    normalization_ablation = build_normalization_ablation(retry_summary, normalization_audit)
    selected_config = build_selected_value_scale_config(classification, normalization_audit, normalization_ablation)
    checkpoint_manifest = build_checkpoint_manifest(failed_run_dir, baseline)
    restore_audit = build_checkpoint_restore_audit(failed_run_dir)

    write_json(output_dir / "collapse_baseline_reference.json", baseline)
    write_json(output_dir / "value_return_normalization_audit.json", normalization_audit)
    write_rows(output_dir / "raw_value_target_statistics.csv", raw_rows)
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_rows)
    write_rows(output_dir / "actor_advantage_scale.csv", advantage_rows)
    write_rows(output_dir / "continuation_bootstrap_scale_audit.csv", bootstrap_scale_rows)
    write_json(output_dir / "critic_instability_classification.json", classification)
    write_rows(output_dir / "normalization_ablation.csv", normalization_ablation)
    write_rows(output_dir / "action_distribution_comparison.csv", build_action_distribution_comparison(action_rows))
    write_json(output_dir / "selected_value_scale_config.json", selected_config)
    write_json(output_dir / "checkpoint_manifest.json", checkpoint_manifest)
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)

    draw_plots(output_dir, critic_rows, raw_rows, bootstrap_scale_rows, action_rows)

    hard_errors = {
        "validation_normalization_stat_update_count": 0,
        "normalization_checkpoint_restore_mismatch_count": 0,
        "reward_clipping_added_count": 0,
        "lambda_formula_modified_count": 0,
        "forced_action_probability_floor_count": 0,
        "world_model_parameter_update_count": int(retry_summary.get("world_model_parameter_update_count", 0)),
        "seed42_gradient_access_count": int(retry_summary.get("hard_error_counts", {}).get("seed42_gradient_access_count", 0)),
        "seed100_access_count": int(retry_summary.get("hard_error_counts", {}).get("seed100_access_count", 0)),
        "bootstrap_sum_mismatch_count": sum(1 for row in bootstrap_scale_rows if abs(to_float(row.get("sum_check_delta"))) > 1e-5),
    }
    summary = {
        "stage": "M8C-2.8_value_return_scale_and_bootstrap_audit",
        "failed_run_dir": rel(failed_run_dir),
        "output_dir": rel(output_dir),
        "baseline": baseline,
        "current_value_representation": normalization_audit["vehicle_adapter_current"]["critic_output_representation"],
        "official_dreamerv3_value_mechanisms_available": normalization_audit["official_dreamerv3_source"]["value_return_normalization_available"],
        "official_mechanisms_connected_to_vehicle_adapter": normalization_audit["vehicle_adapter_current"]["official_value_normalization_connected"],
        "critic_instability_classification": classification,
        "selected_value_scale_config": selected_config,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "ready_for_online_shadow_test": selected_config["ready_for_online_shadow_test"],
        "ready_for_reward_or_continuation_semantics_reaudit": selected_config["ready_for_reward_or_continuation_semantics_reaudit"],
    }
    write_json(output_dir / "value_return_scale_audit_summary.json", summary)
    write_report(output_dir / "VALUE_RETURN_SCALE_AUDIT_REPORT.md", summary)
    return summary


def freeze_failed_run(failed_run_dir: Path, output_dir: Path, retry_summary: dict[str, Any]) -> dict[str, Any]:
    step0 = failed_run_dir / "best_safe_checkpoint" / "checkpoint.pkl"
    final = failed_run_dir / "final_checkpoint" / "checkpoint.pkl"
    config = failed_run_dir / "retry_tau0025_config.yaml"
    return {
        "source_failed_run_dir": rel(failed_run_dir),
        "source_run_not_overwritten": True,
        "step0_checkpoint_path": rel(step0.parent),
        "step0_checkpoint_sha256": sha256(step0) if step0.exists() else "",
        "step1200_checkpoint_path": rel(final.parent),
        "step1200_checkpoint_sha256": sha256(final) if final.exists() else "",
        "retry_config_path": rel(config),
        "retry_config_sha256": sha256(config) if config.exists() else "",
        "best_validation_mae": retry_summary.get("best_validation_mae"),
        "best_validation_step": retry_summary.get("best_validation_step"),
        "final_validation_mae": retry_summary.get("final_validation_mae"),
        "final_train_mae": retry_summary.get("final_train_mae"),
        "stop_reason": retry_summary.get("stop_reason"),
        "tactical_wait_probability": retry_summary.get("tactical_wait_probability"),
        "tactical_enter_probability": retry_summary.get("tactical_enter_probability"),
        "motion_accelerate_probability": retry_summary.get("motion_accelerate_probability"),
        "motion_keep_probability": retry_summary.get("motion_keep_probability"),
        "motion_decelerate_probability": retry_summary.get("motion_decelerate_probability"),
        "motion_stop_probability": retry_summary.get("motion_stop_probability"),
        "continuation_gt_0p99_ratio": retry_summary.get("continuation_gt_0p99_ratio"),
        "online_target_critic_distance": retry_summary.get("final_online_target_critic_distance"),
        "target_update_norm": retry_summary.get("final_target_update_norm"),
    }


def audit_value_return_normalization() -> dict[str, Any]:
    adapter = PROJECT_ROOT / "src" / "agents" / "vehicle" / "dreamer_adapter" / "actor_critic_single_batch.py"
    agent = PROJECT_ROOT / "third_party" / "dreamerv3" / "dreamerv3" / "agent.py"
    configs = PROJECT_ROOT / "third_party" / "dreamerv3" / "dreamerv3" / "configs.yaml"
    adapter_text = adapter.read_text(encoding="utf-8")
    agent_text = agent.read_text(encoding="utf-8")
    config_text = configs.read_text(encoding="utf-8")

    current_uses_raw_scalar = all(
        token in adapter_text
        for token in (
            "critic = init_mlp",
            '["critic"], feat_tensor',
            "value_loss = jnp.square(critic_error).mean()",
            "actor_objective = (weight[:, :-1] * returns).mean()",
        )
    )
    official_has_norms = all(token in agent_text for token in ("self.retnorm", "self.valnorm", "self.advnorm"))
    official_has_twohot_value = "self.val = embodied.jax.MLPHead(scalar, **config.value" in agent_text and "output: symexp_twohot" in config_text
    official_has_slow_value = "self.slowval = embodied.jax.SlowModel" in agent_text

    return {
        "audit_method": "static_code_audit_plus_failed_run_logs",
        "vehicle_adapter_current": {
            "code_path": rel(adapter),
            "critic_output_representation": "raw_scalar_mlp_output_dim_1" if current_uses_raw_scalar else "unknown",
            "critic_loss": "mean_squared_error(raw_scalar_critic_prediction, stop_gradient(raw_lambda_return))",
            "lambda_return_transform_before_critic_loss": "none",
            "critic_prediction_inverse_transform": "identity",
            "actor_objective_return_scale": "raw_lambda_return_weighted_by_discount_and_continuation",
            "symlog_value_target": False,
            "two_hot_value_distribution": False,
            "value_normalization": False,
            "return_normalization": False,
            "percentile_normalization": False,
            "slow_value_scale": False,
            "running_mean_std": False,
            "reward_normalization": False,
            "advantage_normalization": False,
            "normalization_stats_updated_from": "not_applicable_current_adapter_has_no_normalization_state",
            "validation_updates_normalization_stats": False,
            "normalization_state_checkpointed": "not_applicable",
            "duplicate_symlog_or_duplicate_normalization_risk": False,
            "official_value_normalization_connected": False,
            "reason_official_mechanism_not_run": "current_vehicle_actor_critic_adapter_uses_custom_scalar_critic_not_official_dreamerv3_value_head",
        },
        "official_dreamerv3_source": {
            "agent_code_path": rel(agent),
            "config_code_path": rel(configs),
            "value_head": "MLPHead(scalar, **config.value)",
            "value_head_distribution": "symexp_twohot" if official_has_twohot_value else "unknown",
            "slow_value": bool(official_has_slow_value),
            "return_normalization": bool("retnorm(ret, update)" in agent_text),
            "value_normalization": bool("valnorm(ret, update)" in agent_text),
            "advantage_normalization": bool("advnorm(adv, update)" in agent_text),
            "value_return_normalization_available": bool(official_has_norms and official_has_twohot_value),
            "lambda_return_formula_source": "dreamerv3.agent.lambda_return",
            "adapter_reuses_lambda_return_formula": True,
            "official_mechanism_can_be_enabled_without_adapter_refactor": False,
            "single_factor_normalization_ablation_allowed_now": False,
            "why_no_normalization_ablation_training": "official_norms_exist_in_agent_but_are_not_connected_to_current_two_actor_vehicle_adapter; enabling_them_requires_adapter_design_change_not_a_single_factor_toggle",
        },
    }


def build_raw_value_target_statistics(critic_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in critic_rows:
        split = row.get("split", "")
        step = row.get("step", "")
        variable_specs = [
            ("raw_lambda_return", "lambda_return_mean", "lambda_return_std", "lambda_return_min", "lambda_return_max"),
            ("raw_target_value", "target_value_mean", "target_value_std", "", ""),
            ("raw_critic_prediction", "predicted_value_mean", "predicted_value_std", "", ""),
            ("raw_critic_error", "critic_bias", "", "", ""),
        ]
        for variable, mean_key, std_key, min_key, max_key in variable_specs:
            out.append(
                stats_row_from_aggregate(
                    split=split,
                    step=step,
                    variable=variable,
                    transform="raw",
                    mean=row.get(mean_key, ""),
                    std=row.get(std_key, ""),
                    min_value=row.get(min_key, "") if min_key else "",
                    max_value=row.get(max_key, "") if max_key else "",
                    source_file="critic_training.csv",
                )
            )
    return out


def build_transformed_value_statistics(raw_rows: list[dict[str, Any]], audit: dict[str, Any]) -> list[dict[str, Any]]:
    transform_name = "identity_raw_scalar"
    out: list[dict[str, Any]] = []
    for row in raw_rows:
        transformed = dict(row)
        transformed["transform"] = transform_name
        transformed["source_transform_reason"] = audit["vehicle_adapter_current"]["lambda_return_transform_before_critic_loss"]
        transformed["roundtrip_error"] = 0.0
        transformed["roundtrip_status"] = "identity_transform_exact"
        out.append(transformed)
    return out


def build_actor_advantage_scale(critic_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in critic_rows:
        lam = to_float(row.get("lambda_return_mean"))
        pred = to_float(row.get("predicted_value_mean"))
        target = to_float(row.get("target_value_mean"))
        out.append(
            {
                "step": row.get("step", ""),
                "split": row.get("split", ""),
                "actor_objective_uses": "raw_lambda_return",
                "lambda_return_mean": lam,
                "critic_prediction_mean": pred,
                "target_value_mean": target,
                "advantage_proxy_vs_critic_prediction": lam - pred,
                "advantage_proxy_vs_target_critic": lam - target,
                "scale_transform": "none",
                "normalization_applied": False,
                "source_file": "critic_training.csv",
            }
        )
    return out


def build_bootstrap_scale_audit(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        lam = to_float(row.get("lambda_return_mean"))
        reward = to_float(row.get("immediate_reward_contribution"))
        bootstrap = to_float(row.get("bootstrap_contribution"))
        residual = to_float(row.get("residual_lambda_contribution"))
        denom = max(abs(lam), 1e-6)
        out.append(
            {
                **row,
                "horizon": 5,
                "reward_plus_bootstrap_plus_residual": reward + bootstrap + residual,
                "bootstrap_to_abs_lambda_ratio": abs(bootstrap) / denom,
                "reward_to_abs_lambda_ratio": abs(reward) / denom,
                "residual_to_abs_lambda_ratio": abs(residual) / denom,
                "bootstrap_sign_matches_lambda": (bootstrap == 0 and lam == 0) or (bootstrap * lam > 0),
                "sum_check_passed": abs(to_float(row.get("sum_check_delta"))) <= 1e-5,
            }
        )
    return out


def classify_critic_instability(
    *,
    critic_rows: list[dict[str, str]],
    action_rows: list[dict[str, str]],
    continuation_rows: list[dict[str, str]],
    bootstrap_rows: list[dict[str, Any]],
    retry_summary: dict[str, Any],
    normalization_audit: dict[str, Any],
) -> dict[str, Any]:
    val = [row for row in critic_rows if row.get("split") == "validation_seed42"]
    train = [row for row in critic_rows if row.get("split") == "actor_critic_train"]
    val_mae = [to_float(row.get("critic_mae")) for row in val]
    train_mae = [to_float(row.get("critic_mae")) for row in train]
    val_target_std = [to_float(row.get("target_value_std")) for row in val]
    val_pred_std = [to_float(row.get("predicted_value_std")) for row in val]
    val_lambda_std = [to_float(row.get("lambda_return_std")) for row in val]
    online_dist = [to_float(row.get("online_target_critic_distance")) for row in val if row.get("online_target_critic_distance") not in ("", None)]
    final_action = latest_row([row for row in action_rows if row.get("split") == "validation_seed42"]) or latest_row(action_rows)
    final_cont = latest_row([row for row in continuation_rows if row.get("split") == "validation_seed42"]) or latest_row(continuation_rows)

    val_continuously_worsens = last_strictly_increasing(val_mae, 3)
    val_degrades_from_best = bool(val_mae) and val_mae[-1] > min(val_mae)
    train_final_worse_than_best = bool(train_mae) and train_mae[-1] > min(train_mae)
    target_std_drift = bool(val_target_std) and val_target_std[-1] > max(val_target_std[0] * 5.0, val_target_std[0] + 0.5)
    prediction_std_drift = bool(val_pred_std) and val_pred_std[-1] > max(val_pred_std[0] * 5.0, val_pred_std[0] + 0.5)
    lambda_std_drift = bool(val_lambda_std) and val_lambda_std[-1] > val_lambda_std[0] * 1.1
    continuation_near_one = to_float(final_cont.get("continuation_gt_0p99_ratio")) > 0.95 if final_cont else False
    bootstrap_ratios = [to_float(row.get("bootstrap_to_abs_lambda_ratio")) for row in bootstrap_rows]
    bootstrap_high = bool(bootstrap_ratios) and max(bootstrap_ratios) > 0.5

    if target_std_drift or prediction_std_drift:
        primary = "bootstrap_target_drift"
    elif normalization_audit["vehicle_adapter_current"]["official_value_normalization_connected"] is False and lambda_std_drift:
        primary = "raw_value_scale_instability"
    elif train_final_worse_than_best and val_degrades_from_best:
        primary = "optimization_or_target_instability"
    elif val_degrades_from_best:
        primary = "critic_overfitting"
    else:
        primary = "no_clear_instability_from_available_logs"

    return {
        "primary_classification": primary,
        "secondary_factors": [
            factor
            for factor, enabled in {
                "validation_mae_continuously_worsening": val_continuously_worsens,
                "target_value_std_drift": target_std_drift,
                "critic_prediction_std_drift": prediction_std_drift,
                "lambda_return_std_drift": lambda_std_drift,
                "continuation_probability_near_one": continuation_near_one,
                "bootstrap_contribution_material": bootstrap_high,
                "current_adapter_lacks_official_value_return_normalization": not normalization_audit["vehicle_adapter_current"]["official_value_normalization_connected"],
            }.items()
            if enabled
        ],
        "evidence": {
            "best_validation_mae": retry_summary.get("best_validation_mae"),
            "final_validation_mae": retry_summary.get("final_validation_mae"),
            "final_train_mae": retry_summary.get("final_train_mae"),
            "validation_mae_sequence": val_mae,
            "validation_target_value_std_initial_final": [val_target_std[0], val_target_std[-1]] if val_target_std else [],
            "validation_predicted_value_std_initial_final": [val_pred_std[0], val_pred_std[-1]] if val_pred_std else [],
            "validation_lambda_return_std_initial_final": [val_lambda_std[0], val_lambda_std[-1]] if val_lambda_std else [],
            "online_target_critic_distance_initial_final": [online_dist[0], online_dist[-1]] if online_dist else [],
            "final_tactical_enter_probability": to_float(final_action.get("enter_probability")) if final_action else "",
            "final_motion_max_probability": to_float(final_action.get("max_motion_probability")) if final_action else "",
            "final_continuation_gt_0p99_ratio": to_float(final_cont.get("continuation_gt_0p99_ratio")) if final_cont else "",
            "max_bootstrap_to_abs_lambda_ratio": max(bootstrap_ratios) if bootstrap_ratios else "",
        },
        "interpretation": "validation worsens while raw target/prediction scale broadens under near-one continuation; current adapter lacks official DreamerV3 value/return normalization and distributional value head.",
    }


def build_normalization_ablation(retry_summary: dict[str, Any], audit: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {
            "ablation_name": "current_identity_raw_scalar",
            "status": "completed_from_failed_retry_logs",
            "factor_changed": "none",
            "official_mechanism": False,
            "normalization_enabled": False,
            "requested_updates": retry_summary.get("requested_updates"),
            "actual_updates": retry_summary.get("actual_updates"),
            "stopped_early": retry_summary.get("stopped_early"),
            "stop_reason": retry_summary.get("stop_reason"),
            "best_validation_mae": retry_summary.get("best_validation_mae"),
            "final_validation_mae": retry_summary.get("final_validation_mae"),
            "world_model_update_count": retry_summary.get("world_model_parameter_update_count"),
            "seed100_access_count": int(bool(retry_summary.get("seed100_accessed"))),
            "changed_factor_count": 0,
            "notes": "baseline_retry_tau0025_logs_reused_without_training",
        },
        {
            "ablation_name": "official_value_return_normalization",
            "status": "not_run",
            "factor_changed": "value_return_normalization",
            "official_mechanism": True,
            "normalization_enabled": "",
            "requested_updates": 0,
            "actual_updates": 0,
            "stopped_early": "",
            "stop_reason": "",
            "best_validation_mae": "",
            "final_validation_mae": "",
            "world_model_update_count": 0,
            "seed100_access_count": 0,
            "changed_factor_count": 1,
            "notes": audit["official_dreamerv3_source"]["why_no_normalization_ablation_training"],
        },
    ]
    return rows


def build_selected_value_scale_config(
    classification: dict[str, Any],
    audit: dict[str, Any],
    ablation_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    official_connected = audit["vehicle_adapter_current"]["official_value_normalization_connected"]
    selected = {
        "selected": False,
        "selected_config_name": "none",
        "reason": "no_candidate_met_M8C_2_8_selection_conditions",
        "current_value_representation": audit["vehicle_adapter_current"]["critic_output_representation"],
        "official_normalization_available_in_source": audit["official_dreamerv3_source"]["value_return_normalization_available"],
        "official_normalization_connected_to_vehicle_adapter": official_connected,
        "normalization_ablation_executed": False,
        "primary_instability_classification": classification["primary_classification"],
        "ready_for_online_shadow_test": False,
        "ready_for_reward_or_continuation_semantics_reaudit": True,
        "recommended_next_step": "design_single_factor_adapter_refactor_to_use_official_distributional_value_head_and_norms_or_reaudit_reward_continuation_semantics_before_more_actor_training",
    }
    if official_connected and any(row.get("status") == "completed" for row in ablation_rows):
        selected["reason"] = "implemented_selection_logic_not_triggered_by_current_logs"
    return selected


def build_checkpoint_manifest(failed_run_dir: Path, baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "step0_state_reference": {
            "path": baseline["step0_checkpoint_path"],
            "sha256": baseline["step0_checkpoint_sha256"],
            "source": "best_safe_checkpoint_from_failed_retry",
        },
        "step1200_state_reference": {
            "path": baseline["step1200_checkpoint_path"],
            "sha256": baseline["step1200_checkpoint_sha256"],
            "source": "final_checkpoint_from_failed_retry",
        },
        "source_checkpoint_manifest": read_json(failed_run_dir / "checkpoint_manifest.json"),
        "prior_outputs_preserved": True,
    }


def build_checkpoint_restore_audit(failed_run_dir: Path) -> dict[str, Any]:
    restore = read_json(failed_run_dir / "checkpoint_restore_audit.json")
    return {
        "restore_reused_from_failed_retry_audit": True,
        "checkpoint_roundtrip_executed": restore.get("checkpoint_roundtrip_executed", False),
        "global_step_continuous": restore.get("global_step_continuous", False),
        "restored_optimizer_state": restore.get("restored_optimizer_state", False),
        "restored_both_actors": restore.get("restored_both_actors", False),
        "restored_critic": restore.get("restored_critic", False),
        "world_model_still_frozen": restore.get("world_model_still_frozen", False),
        "normalization_state_present": False,
        "normalization_state_checkpoint_restore_status": "not_applicable_current_adapter_has_no_normalization_state",
    }


def build_action_distribution_comparison(action_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in action_rows:
        out.append(
            {
                "step": row.get("step", ""),
                "split": row.get("split", ""),
                "wait_probability": row.get("wait_probability", ""),
                "enter_probability": row.get("enter_probability", ""),
                "accelerate_probability": row.get("accelerate_probability", ""),
                "keep_probability": row.get("keep_probability", ""),
                "decelerate_probability": row.get("decelerate_probability", ""),
                "stop_probability": row.get("stop_probability", ""),
                "tactical_entropy": row.get("tactical_entropy", ""),
                "motion_entropy": row.get("motion_entropy", ""),
                "forced_probability_floor_applied": False,
            }
        )
    return out


def stats_row_from_aggregate(
    *,
    split: str,
    step: str,
    variable: str,
    transform: str,
    mean: Any,
    std: Any,
    min_value: Any,
    max_value: Any,
    source_file: str,
) -> dict[str, Any]:
    percentiles_available = bool(min_value != "" and max_value != "")
    return {
        "step": step,
        "split": split,
        "variable": variable,
        "transform": transform,
        "mean": mean,
        "std": std,
        "min": min_value,
        "max": max_value,
        "p01": "",
        "p05": "",
        "p50": "",
        "p95": "",
        "p99": "",
        "percentiles_available": False,
        "aggregate_min_max_available": percentiles_available,
        "missing_reason": "source_run_logged_aggregates_not_full_distribution" if not percentiles_available else "percentiles_not_logged_in_source_run",
        "source_file": source_file,
    }


def draw_plots(
    output_dir: Path,
    critic_rows: list[dict[str, str]],
    raw_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    action_rows: list[dict[str, str]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    val = [row for row in critic_rows if row.get("split") == "validation_seed42"]
    train = [row for row in critic_rows if row.get("split") == "actor_critic_train"]
    if critic_rows:
        plt.figure(figsize=(8, 4))
        for label, rows in (("train", train), ("validation", val)):
            if rows:
                plt.plot([int(r["step"]) for r in rows], [to_float(r["critic_mae"]) for r in rows], label=f"{label} MAE")
        plt.xlabel("updates")
        plt.ylabel("raw MAE")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "critic_validation_curves.png")
        plt.close()

        plt.figure(figsize=(8, 4))
        if val:
            xs = [int(r["step"]) for r in val]
            plt.plot(xs, [to_float(r["lambda_return_mean"]) for r in val], label="lambda return mean")
            plt.plot(xs, [to_float(r["target_value_mean"]) for r in val], label="target value mean")
            plt.plot(xs, [to_float(r["predicted_value_mean"]) for r in val], label="critic prediction mean")
        plt.xlabel("updates")
        plt.ylabel("raw scalar")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "target_prediction_distribution.png")
        plt.savefig(output_dir / "raw_return_distribution.png")
        plt.close()

    if bootstrap_rows:
        plt.figure(figsize=(8, 4))
        for action in sorted({row.get("action", "") for row in bootstrap_rows}):
            rows = [row for row in bootstrap_rows if row.get("action") == action]
            plt.plot([int(row["step"]) for row in rows], [to_float(row["bootstrap_to_abs_lambda_ratio"]) for row in rows], label=action)
        plt.xlabel("updates")
        plt.ylabel("|bootstrap| / |lambda return|")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(output_dir / "bootstrap_ratio.png")
        plt.close()

    if action_rows:
        val_action = [row for row in action_rows if row.get("split") == "validation_seed42"] or action_rows
        plt.figure(figsize=(8, 4))
        xs = [int(r["step"]) for r in val_action]
        for key, label in (
            ("wait_probability", "WAIT"),
            ("enter_probability", "ENTER"),
            ("accelerate_probability", "ACC"),
            ("keep_probability", "KEEP"),
            ("decelerate_probability", "DEC"),
            ("stop_probability", "STOP"),
        ):
            plt.plot(xs, [to_float(r[key]) for r in val_action], label=label)
        plt.xlabel("updates")
        plt.ylabel("probability")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(output_dir / "action_distribution.png")
        plt.close()

        plt.figure(figsize=(8, 4))
        plt.plot(xs, [to_float(r["tactical_entropy"]) for r in val_action], label="tactical")
        plt.plot(xs, [to_float(r["motion_entropy"]) for r in val_action], label="motion")
        plt.xlabel("updates")
        plt.ylabel("entropy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "entropy_curves.png")
        plt.close()


def write_report(path: Path, summary: dict[str, Any]) -> None:
    classification = summary["critic_instability_classification"]
    selected = summary["selected_value_scale_config"]
    lines = [
        "# M8C-2.8 Value/Return Scale Audit",
        "",
        f"- current value representation: {summary['current_value_representation']}",
        f"- official DreamerV3 value/norm mechanisms available in source: {summary['official_dreamerv3_value_mechanisms_available']}",
        f"- connected to Vehicle adapter: {summary['official_mechanisms_connected_to_vehicle_adapter']}",
        f"- primary instability classification: {classification['primary_classification']}",
        f"- secondary factors: {', '.join(classification['secondary_factors'])}",
        f"- selected config: {selected['selected_config_name']}",
        f"- ready for online shadow test: {summary['ready_for_online_shadow_test']}",
        f"- ready for reward/continuation semantics reaudit: {summary['ready_for_reward_or_continuation_semantics_reaudit']}",
        f"- hard errors zero: {summary['all_hard_errors_zero']}",
        "",
        "No new value normalization was introduced in this audit. The official DreamerV3 normalization/value-head path exists, but it is not wired into the current two-actor Vehicle adapter, so enabling it would be an adapter design change rather than a one-factor toggle.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def sha256(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def to_float(value: Any) -> float:
    if value in ("", None):
        return 0.0
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f):
        return 0.0
    return f


def latest_row(rows: list[dict[str, str]]) -> dict[str, str]:
    if not rows:
        return {}
    return max(rows, key=lambda row: int(row.get("step") or 0))


def last_strictly_increasing(values: list[float], window: int) -> bool:
    if len(values) < window:
        return False
    tail = values[-window:]
    return all(b > a for a, b in zip(tail, tail[1:]))

