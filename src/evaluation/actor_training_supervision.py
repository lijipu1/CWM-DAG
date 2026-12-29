from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SupervisionThresholds:
    regular_interval_updates: int = 100
    deep_interval_updates: int = 500
    worsening_window: int = 3
    tactical_probability_limit: float = 0.98
    motion_probability_limit: float = 0.95
    minimum_tactical_entropy: float = 0.02
    minimum_motion_entropy: float = 0.005
    critic_mae_worsen_factor: float = 1.5
    critic_mae_degradation_from_best_factor: float = 1.25
    continuation_high_ratio_worsen_factor: float = 1.25


def supervise_actor_training(
    *,
    run_dir: Path,
    output_dir: Path,
    ablation_dir: Path | None = None,
    thresholds: SupervisionThresholds | None = None,
) -> dict[str, Any]:
    thresholds = thresholds or SupervisionThresholds()
    run_dir = run_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = _read_json(run_dir / "run_manifest.json")
    critic_rows = _read_rows(run_dir / "critic_training.csv")
    action_rows = _read_rows(run_dir / "action_distribution.csv")
    continuation_rows = _read_rows(run_dir / "continuation_statistics.csv")
    exploitation_rows = _read_rows(run_dir / "model_exploitation_audit.csv")
    counterfactual_rows = _read_rows(run_dir / "counterfactual_action_returns.csv")
    bootstrap_rows = _read_rows(run_dir / "continuation_bootstrap_decomposition.csv")

    regular_rows = build_regular_checks(
        manifest=manifest,
        critic_rows=critic_rows,
        action_rows=action_rows,
        continuation_rows=continuation_rows,
        exploitation_rows=exploitation_rows,
        thresholds=thresholds,
    )
    deep_rows = build_deep_checks(
        counterfactual_rows=counterfactual_rows,
        bootstrap_rows=bootstrap_rows,
        exploitation_rows=exploitation_rows,
        thresholds=thresholds,
    )
    write_rows(output_dir / "supervision_100_update_checks.csv", regular_rows)
    write_rows(output_dir / "supervision_500_update_diagnostics.csv", deep_rows)

    ablation_summary = summarize_ablation(ablation_dir) if ablation_dir else {}
    summary = build_summary(
        manifest=manifest,
        regular_rows=regular_rows,
        deep_rows=deep_rows,
        ablation_summary=ablation_summary,
        thresholds=thresholds,
        run_dir=run_dir,
    )
    write_json(output_dir / "supervision_summary.json", summary)
    write_markdown(output_dir / "SUPERVISION_REPORT.md", summary, regular_rows, deep_rows, ablation_summary)
    return summary


def build_regular_checks(
    *,
    manifest: dict[str, Any],
    critic_rows: list[dict[str, str]],
    action_rows: list[dict[str, str]],
    continuation_rows: list[dict[str, str]],
    exploitation_rows: list[dict[str, str]],
    thresholds: SupervisionThresholds,
) -> list[dict[str, Any]]:
    critic_by_step = _latest_by_step([row for row in critic_rows if row.get("split") == "validation_seed42"])
    train_critic_by_step = _latest_by_step([row for row in critic_rows if row.get("split") == "actor_critic_train"])
    action_by_step = _latest_by_step([row for row in action_rows if row.get("split") == "validation_seed42"])
    if not action_by_step:
        action_by_step = _latest_by_step(action_rows)
    cont_by_step = _latest_by_step([row for row in continuation_rows if row.get("split") == "validation_seed42"])
    exploit_by_step = _latest_by_step([row for row in exploitation_rows if row.get("split") == "validation_seed42"])
    steps = sorted({*critic_by_step.keys(), *action_by_step.keys(), *cont_by_step.keys(), *exploit_by_step.keys()})

    validation_mae_history: list[float] = []
    best_mae = float("inf")
    initial_mae = None
    rows: list[dict[str, Any]] = []
    hard_error_reasons = global_hard_error_reasons(manifest)

    for step in steps:
        if step % thresholds.regular_interval_updates != 0:
            continue
        critic = critic_by_step.get(step, {})
        train_critic = train_critic_by_step.get(step, {})
        action = action_by_step.get(step, {})
        cont = cont_by_step.get(step, {})
        exploit = exploit_by_step.get(step, {})

        critic_mae = _float_or_none(critic.get("critic_mae"))
        if critic_mae is not None:
            validation_mae_history.append(critic_mae)
            if initial_mae is None:
                initial_mae = critic_mae
            best_mae = min(best_mae, critic_mae)

        reasons = list(hard_error_reasons)
        decision = "continue"
        if critic_mae is not None and initial_mae is not None:
            if critic_mae > initial_mae * thresholds.critic_mae_worsen_factor:
                reasons.append("critic_validation_mae_exceeds_initial_limit")
            if best_mae < float("inf") and critic_mae > best_mae * thresholds.critic_mae_degradation_from_best_factor:
                reasons.append("critic_validation_mae_degraded_from_best")
        if _last_strictly_increasing(validation_mae_history, thresholds.worsening_window):
            reasons.append("critic_validation_mae_continuously_worsening")

        max_tactical = _float(action.get("max_tactical_probability"))
        max_motion = _float(action.get("max_motion_probability"))
        tactical_entropy = _float(action.get("tactical_entropy"))
        motion_entropy = _float(action.get("motion_entropy"))
        if max_tactical > thresholds.tactical_probability_limit:
            reasons.append("tactical_action_near_collapse")
        if max_motion > thresholds.motion_probability_limit:
            reasons.append("motion_action_near_collapse")
        if tactical_entropy < thresholds.minimum_tactical_entropy:
            reasons.append("tactical_entropy_too_low")
        if motion_entropy < thresholds.minimum_motion_entropy:
            reasons.append("motion_entropy_too_low")

        if reasons:
            decision = "stop" if any(reason in STOP_REASONS for reason in reasons) else "watch"

        rows.append(
            {
                "step": step,
                "decision": decision,
                "reasons": "|".join(reasons),
                "critic_validation_mae": _empty_if_none(critic_mae),
                "critic_validation_value_loss": critic.get("value_loss", ""),
                "critic_train_mae": train_critic.get("critic_mae", ""),
                "critic_train_value_loss": train_critic.get("value_loss", ""),
                "wait_probability": action.get("wait_probability", ""),
                "enter_probability": action.get("enter_probability", ""),
                "accelerate_probability": action.get("accelerate_probability", ""),
                "keep_probability": action.get("keep_probability", ""),
                "decelerate_probability": action.get("decelerate_probability", ""),
                "stop_probability": action.get("stop_probability", ""),
                "tactical_entropy": action.get("tactical_entropy", ""),
                "motion_entropy": action.get("motion_entropy", ""),
                "continuation_gt_0p99_ratio": cont.get("continuation_gt_0p99_ratio", ""),
                "continuation_mean": cont.get("continuation_mean", ""),
                "extreme_high_predicted_reward_ratio": exploit.get("extreme_high_predicted_reward_ratio", ""),
                "out_of_support_action_ratio": exploit.get("out_of_support_action_ratio", ""),
                "model_exploitation_hard_error": exploit.get("model_exploitation_hard_error", ""),
            }
        )
    return rows


def build_deep_checks(
    *,
    counterfactual_rows: list[dict[str, str]],
    bootstrap_rows: list[dict[str, str]],
    exploitation_rows: list[dict[str, str]],
    thresholds: SupervisionThresholds,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    exploit_by_step = _latest_by_step([row for row in exploitation_rows if row.get("split") == "validation_seed42"])
    for row in counterfactual_rows:
        step = _int(row.get("step"))
        if step % thresholds.deep_interval_updates != 0:
            continue
        exploit = exploit_by_step.get(step, {})
        rows.append(
            {
                "step": step,
                "diagnostic_type": "counterfactual_action_return",
                "action": row.get("motion_action", row.get("tactical_action", "")),
                "lambda_return_mean": row.get("lambda_return_mean", ""),
                "lambda_return_h1": row.get("lambda_return_h1", ""),
                "lambda_return_h3": row.get("lambda_return_h3", ""),
                "lambda_return_h5": row.get("lambda_return_h5", ""),
                "lambda_return_h10": row.get("lambda_return_h10", ""),
                "lambda_return_h15": row.get("lambda_return_h15", ""),
                "immediate_predicted_reward": row.get("immediate_predicted_reward", ""),
                "predicted_continuation_mean": row.get("predicted_continuation_mean", ""),
                "target_value_mean": row.get("target_value_mean", ""),
                "bootstrap_contribution": "",
                "continuation_probability": "",
                "sum_check_delta": "",
                "extreme_high_predicted_reward_ratio": exploit.get("extreme_high_predicted_reward_ratio", ""),
                "out_of_support_action_ratio": exploit.get("out_of_support_action_ratio", ""),
            }
        )
    for row in bootstrap_rows:
        step = _int(row.get("step"))
        if step % thresholds.deep_interval_updates != 0:
            continue
        rows.append(
            {
                "step": step,
                "diagnostic_type": "bootstrap_decomposition",
                "action": row.get("action", ""),
                "lambda_return_mean": row.get("lambda_return_mean", ""),
                "lambda_return_h1": "",
                "lambda_return_h3": "",
                "lambda_return_h5": "",
                "lambda_return_h10": "",
                "lambda_return_h15": "",
                "immediate_predicted_reward": row.get("immediate_reward_contribution", ""),
                "predicted_continuation_mean": "",
                "target_value_mean": row.get("target_value_mean", ""),
                "bootstrap_contribution": row.get("bootstrap_contribution", ""),
                "continuation_probability": row.get("continuation_probability", ""),
                "sum_check_delta": row.get("sum_check_delta", ""),
                "extreme_high_predicted_reward_ratio": "",
                "out_of_support_action_ratio": "",
            }
        )
    rows.sort(key=lambda item: (int(item["step"]), item["diagnostic_type"], item["action"]))
    return rows


def summarize_ablation(ablation_dir: Path | None) -> dict[str, Any]:
    if not ablation_dir:
        return {}
    ablation_dir = ablation_dir.resolve()
    selected = _read_json(ablation_dir / "selected_configuration.json")
    horizon = _read_rows(ablation_dir / "horizon_ablation.csv")
    critic_lr = _read_rows(ablation_dir / "critic_lr_ablation.csv")
    return {
        "ablation_dir": str(ablation_dir),
        "selected": selected,
        "horizon_rows": horizon,
        "critic_lr_rows": critic_lr,
    }


def build_summary(
    *,
    manifest: dict[str, Any],
    regular_rows: list[dict[str, Any]],
    deep_rows: list[dict[str, Any]],
    ablation_summary: dict[str, Any],
    thresholds: SupervisionThresholds,
    run_dir: Path,
) -> dict[str, Any]:
    latest = regular_rows[-1] if regular_rows else {}
    stop_rows = [row for row in regular_rows if row["decision"] == "stop"]
    watch_rows = [row for row in regular_rows if row["decision"] == "watch"]
    issue_class = classify_issue(regular_rows)
    recommendation = "do_not_continue_original_training"
    if ablation_summary:
        selected = ablation_summary.get("selected", {})
        if selected.get("ready_for_3000_step_full_replay_training") is True:
            recommendation = "candidate_ready_for_guarded_3000_step_retry"
        elif selected.get("ablation_name"):
            recommendation = "run_next_single_factor_ablation_before_full_training"
    return {
        "stage": "actor_training_supervision",
        "run_dir": str(run_dir),
        "regular_check_interval_updates": thresholds.regular_interval_updates,
        "deep_diagnostic_interval_updates": thresholds.deep_interval_updates,
        "latest_step": latest.get("step", ""),
        "latest_decision": latest.get("decision", ""),
        "latest_reasons": latest.get("reasons", ""),
        "stop_required": bool(stop_rows),
        "stop_step_first": stop_rows[0]["step"] if stop_rows else "",
        "watch_step_count": len(watch_rows),
        "stop_step_count": len(stop_rows),
        "manifest_stop_reason": manifest.get("stop_reason", ""),
        "manifest_stopped_early": manifest.get("stopped_early", False),
        "issue_classification": issue_class,
        "recommendation": recommendation,
        "world_model_parameter_update_count": manifest.get("world_model_parameter_update_count", ""),
        "seed100_accessed": manifest.get("seed100_accessed", ""),
        "all_hard_errors_zero": manifest.get("all_hard_errors_zero", False),
        "ready_for_sumo_short_online_policy_smoke_test": manifest.get("ready_for_sumo_short_online_policy_smoke_test", False),
        "deep_diagnostic_row_count": len(deep_rows),
        "ablation_selected": ablation_summary.get("selected", {}),
    }


def classify_issue(rows: list[dict[str, Any]]) -> str:
    val_mae = [_float(row.get("critic_validation_mae")) for row in rows if row.get("critic_validation_mae") != ""]
    train_mae = [_float(row.get("critic_train_mae")) for row in rows if row.get("critic_train_mae") != ""]
    enter = [_float(row.get("enter_probability")) for row in rows if row.get("enter_probability") != ""]
    max_motion = [
        max(
            _float(row.get("accelerate_probability")),
            _float(row.get("keep_probability")),
            _float(row.get("decelerate_probability")),
            _float(row.get("stop_probability")),
        )
        for row in rows
        if row.get("accelerate_probability") != ""
    ]
    if len(val_mae) >= 3 and _last_strictly_increasing(val_mae, 3):
        if len(train_mae) >= 2 and train_mae[-1] <= train_mae[0]:
            return "critic_overfitting_or_bootstrap_drift"
        return "critic_target_or_optimization_instability"
    if enter and enter[-1] > 0.98:
        return "tactical_actor_enter_near_collapse"
    if max_motion and max_motion[-1] > 0.95:
        return "motion_actor_near_collapse"
    return "requires_continued_guarded_diagnosis"


def global_hard_error_reasons(manifest: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    hard = manifest.get("hard_error_counts", {})
    for key, value in hard.items():
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = 0
        if number != 0:
            reasons.append(key)
    if manifest.get("world_model_parameter_update_count", 0):
        reasons.append("world_model_parameter_updated")
    if manifest.get("seed100_accessed", False):
        reasons.append("seed100_accessed")
    return reasons


STOP_REASONS = {
    "critic_validation_mae_exceeds_initial_limit",
    "critic_validation_mae_degraded_from_best",
    "critic_validation_mae_continuously_worsening",
    "tactical_action_near_collapse",
    "motion_action_near_collapse",
    "tactical_entropy_too_low",
    "motion_entropy_too_low",
    "world_model_parameter_updated",
    "seed100_accessed",
}


def write_markdown(
    path: Path,
    summary: dict[str, Any],
    regular_rows: list[dict[str, Any]],
    deep_rows: list[dict[str, Any]],
    ablation_summary: dict[str, Any],
) -> None:
    latest = regular_rows[-1] if regular_rows else {}
    selected = ablation_summary.get("selected", {}) if ablation_summary else {}
    text = [
        "# Actor-Critic 训练监督报告",
        "",
        f"- 监督频率：每 {summary['regular_check_interval_updates']} updates 做常规检查。",
        f"- 深度诊断：每 {summary['deep_diagnostic_interval_updates']} updates 做反事实回报、bootstrap 和 model exploitation 检查。",
        f"- 最新 step：{summary['latest_step']}",
        f"- 最新决策：{summary['latest_decision']}",
        f"- 停止原因：{summary['latest_reasons'] or summary['manifest_stop_reason']}",
        f"- 问题分类：{summary['issue_classification']}",
        f"- 建议：{summary['recommendation']}",
        f"- hard errors 全零：{summary['all_hard_errors_zero']}",
        f"- seed100 accessed：{summary['seed100_accessed']}",
        "",
        "## 最新常规检查",
        "",
        f"- Critic validation MAE：{latest.get('critic_validation_mae', '')}",
        f"- Tactical WAIT/ENTER：{latest.get('wait_probability', '')} / {latest.get('enter_probability', '')}",
        f"- Motion ACC/KEEP/DEC/STOP：{latest.get('accelerate_probability', '')} / {latest.get('keep_probability', '')} / {latest.get('decelerate_probability', '')} / {latest.get('stop_probability', '')}",
        f"- Tactical entropy：{latest.get('tactical_entropy', '')}",
        f"- Motion entropy：{latest.get('motion_entropy', '')}",
        f"- continuation >0.99 ratio：{latest.get('continuation_gt_0p99_ratio', '')}",
        "",
        "## 消融摘要",
        "",
    ]
    if selected:
        text.extend(
            [
                f"- selected：{selected.get('selected')}",
                f"- best relative ablation：{selected.get('ablation_name')}",
                f"- changed factor：{selected.get('factor_changed')}={selected.get('factor_value')}",
                f"- final validation MAE：{selected.get('final_validation_mae')}",
                f"- ready_for_3000_step_full_replay_training：{selected.get('ready_for_3000_step_full_replay_training')}",
            ]
        )
    else:
        text.append("- 未提供消融目录。")
    text.extend(
        [
            "",
            "## 结论",
            "",
            "当前监督判定不支持继续原始 full Replay Actor-Critic 训练。应优先做单因素稳定性消融，而不是简单增加 update 数。",
            f"深度诊断记录数：{len(deep_rows)}",
            "",
        ]
    )
    path.write_text("\n".join(text), encoding="utf-8")


def _latest_by_step(rows: list[dict[str, str]]) -> dict[int, dict[str, str]]:
    by_step: dict[int, dict[str, str]] = {}
    for row in rows:
        by_step[_int(row.get("step"))] = row
    return by_step


def _last_strictly_increasing(values: list[float], count: int) -> bool:
    if len(values) < count:
        return False
    recent = values[-count:]
    return all(b > a for a, b in zip(recent, recent[1:]))


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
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


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _int(value: Any) -> int:
    if value in (None, ""):
        return 0
    return int(float(value))


def _float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _empty_if_none(value: float | None) -> str | float:
    return "" if value is None else value

