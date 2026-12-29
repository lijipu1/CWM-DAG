from __future__ import annotations

import csv
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np


def generate_hierarchical_architecture_audit(
    *, project_root: Path, status: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    project_root = Path(project_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vehicle_d6 = _json(
        project_root
        / "outputs/vehicle_dreamer/m8c_d6_vehicle_support_actor_critic_100_smoke/d6_gate.json"
    )
    vehicle_d6r = _json(
        project_root
        / "outputs/vehicle_dreamer/m8c_d6r_actor_reentry_decomposition_audit/run_manifest.json"
    )
    replay = _json(
        project_root / "outputs/hierarchical_dreamer/roadside_replay_v1/manifest.json"
    )
    roadside_wm = _json(
        project_root
        / "outputs/hierarchical_dreamer/roadside_world_model_single_batch/run_manifest.json"
    )
    verification = _json(output_dir / "verification.json")
    parameter_counts = {
        "vehicle_world_model": _checkpoint_parameter_count(
            project_root / "outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint/checkpoint.pkl",
            key="params",
        ),
        "roadside_world_model": _checkpoint_parameter_count(
            project_root
            / "outputs/hierarchical_dreamer/roadside_world_model_single_batch/final_checkpoint/checkpoint.pkl",
            key="params",
        ),
        "vehicle_tactical_actor": 459_778,
        "vehicle_motion_actor": 460_292,
        "vehicle_value_stack": 524_799,
        "roadside_actor": 490_096,
        "roadside_online_value": 526_847,
        "roadside_slow_value": 526_847,
        "roadside_diffusion_denoiser": 553_220,
    }
    model_io = _model_io_rows(parameter_counts)
    _write_csv(output_dir / "model_io_and_architecture.csv", model_io)
    gates = {
        "ready_for_sumo_shadow": False,
        "ready_for_sumo_online": False,
        "blocking_gates": [
            {
                "gate": "vehicle_actor_critic_D6",
                "status": "BLOCKED",
                "evidence": "D6 stopped at 60/100 updates; raw validation MAE 0.5220 -> 0.6125.",
            },
            {
                "gate": "roadside_world_model_full_offline",
                "status": "BLOCKED",
                "evidence": "Only one single-batch update has passed; no reviewed full checkpoint exists.",
            },
            {
                "gate": "candidate_phase_counterfactual_diffusion_data",
                "status": "BLOCKED",
                "evidence": "M7.5 logs contain executed phases only; unchosen phase outcomes are not factual labels.",
            },
            {
                "gate": "roadside_diffusion_and_actor_training",
                "status": "BLOCKED",
                "evidence": "Code is ready, but reviewed latent/dataset/model checkpoints do not exist.",
            },
            {
                "gate": "VLM_long_tail_provider",
                "status": "DISABLED",
                "evidence": "Only bounded structured interface is present; no reviewed VLM endpoint/checkpoint is configured.",
            },
        ],
    }
    (output_dir / "dependency_gate.json").write_text(
        json.dumps(gates, indent=2, sort_keys=True), encoding="utf-8"
    )
    audit = {
        "stage": "hierarchical_dreamer_implementation_audit",
        "framework": "official/local JAX DreamerV3; no PyTorch migration",
        "map_changed": False,
        "m7_5_rule_authority_changed": False,
        "sumo_online_started": False,
        "sumo_shadow_started": False,
        "seed100_access_count": 0,
        "architecture_status": status,
        "parameter_counts": parameter_counts,
        "roadside_replay": {
            "transition_count": replay.get("transition_count"),
            "train_transition_count": replay.get("train_transition_count"),
            "validation_transition_count": replay.get("validation_transition_count"),
            "observation_dimension": replay.get("observation_dimension"),
            "action_dimension": replay.get("action_dimension"),
            "minimum_hold_mask_extension_count": replay.get(
                "minimum_hold_mask_extension_count"
            ),
        },
        "roadside_world_model_single_batch": {
            "updates": roadside_wm.get("updates"),
            "initial_train_loss": _nested(roadside_wm, "initial_train", "total_model_loss"),
            "final_train_loss": _nested(roadside_wm, "final_train", "total_model_loss"),
            "initial_validation_loss": _nested(
                roadside_wm, "initial_validation", "total_model_loss"
            ),
            "final_validation_loss": _nested(
                roadside_wm, "final_validation", "total_model_loss"
            ),
            "all_hard_errors_zero": roadside_wm.get("all_hard_errors_zero"),
            "approved_for_downstream": False,
        },
        "vehicle_latest_gate": {
            "d6_pass": vehicle_d6.get("d6_pass"),
            "updates_completed": vehicle_d6.get("updates_completed"),
            "validation_raw_mae_initial": vehicle_d6.get("initial_validation_raw_mae"),
            "validation_raw_mae_final": vehicle_d6.get("final_validation_raw_mae"),
            "d6r_stage0_pass": vehicle_d6r.get("stage0_pass"),
            "d6r_primary_finding": vehicle_d6r.get("primary_finding"),
        },
        "gates": gates,
        "verification": verification,
    }
    (output_dir / "architecture_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )
    report = _report(audit, model_io)
    report_path = output_dir / "hierarchical_model_diagnostic_report_zh.md"
    report_path.write_text(report, encoding="utf-8")
    return {**audit, "report_path": str(report_path)}


def _model_io_rows(counts: dict[str, int]) -> list[dict[str, Any]]:
    return [
        _row("M7.5 rule authority", "global/local SUMO state, ICV requests, HDV legal state", "legal candidates, grants, fallback commands", "CandidateGenerator + RulePhaseSelector + GrantManager + HDVLawPolicy + SafetyGate", 0, "READY"),
        _row("Vehicle World Model", "60-D observation; 13-D hierarchical action", "1536-D posterior/prior latent; reconstruction; reward; continuation", "Encoder 3x512; RSSM deter512 + 32x32 categorical; Decoder 3x512; 255-bin reward; binary continuation", counts["vehicle_world_model"], "TRAINED_FROZEN"),
        _row("TacticalActor", "1536-D Vehicle latent", "WAIT/ENTER masked categorical", "MLP 1536-256-256-2", counts["vehicle_tactical_actor"], "INTERFACE_READY_D6_BLOCKED"),
        _row("MotionActor", "1536-D Vehicle latent; only authorized safe ENTER states", "ACCELERATE/KEEP/DECELERATE/STOP masked categorical", "MLP 1536-256-256-4", counts["vehicle_motion_actor"], "INTERFACE_READY_D6_BLOCKED"),
        _row("Vehicle ValueStack", "1536-D imagined latent", "255-bin value distribution and raw value", "MLP 1536-256-256-255; vehicle support z about [-3.2506,3.2506]", counts["vehicle_value_stack"], "VALUE_ONLY_PASS_ACTOR_REENTRY_BLOCKED"),
        _row("Roadside Replay V1", "frozen M7.5 formal logs", "328-D observation, 112-D phase action/masks, reward, continuation", "12 movements x 8 features + global/context + current phase + legal phase mask", 0, "READY"),
        _row("Roadside World Model", "328-D observation; 112-D selected phase", "1536-D posterior/prior latent; reconstruction; reward; continuation", "Official Encoder 3x512; RSSM deter512 + 32x32; Decoder 3x512; reward/continuation heads", counts["roadside_world_model"], "SINGLE_BATCH_PASS_NOT_TRAINED"),
        _row("Roadside Diffusion", "1536-D Roadside latent + 64-D phase embedding + agent mask", "25-step x up to 32-agent trajectory samples and collision risk", "Conditional DDPM MLP 1642-256-256-256-4; 20 diffusion steps", counts["roadside_diffusion_denoiser"], "CODE_READY_NO_DATA_OR_CHECKPOINT"),
        _row("Roadside Actor", "1536-D latent + 8-D bounded VLM context + 112-D legal mask", "112 phase logits/probabilities", "MLP 1544-256-256-112", counts["roadside_actor"], "CODE_READY_NOT_TRAINED"),
        _row("Roadside Value", "1536-D latent + 8-D bounded VLM context", "255-bin value distribution and raw value", "MLP 1544-256-256-255; train-only support metadata required; Slow Value EMA", counts["roadside_online_value"], "CODE_READY_NOT_TRAINED"),
        _row("VLM System-2", "BEV plus structured scene/event schema", "bounded TTC/PET/risk/reward guidance for next episode", "versioned JSON validation; 0.5 Hz/event-triggered; no free-form CoT dependency", 0, "INTERFACE_READY_DISABLED"),
    ]


def _row(name: str, inputs: str, outputs: str, architecture: str, parameters: int, status: str) -> dict[str, Any]:
    return {"module": name, "inputs": inputs, "outputs": outputs, "architecture": architecture, "parameter_count": parameters, "status": status}


def _report(audit: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    vehicle = audit["vehicle_latest_gate"]
    roadside = audit["roadside_world_model_single_batch"]
    table = "\n".join(
        f"| {row['module']} | {row['inputs']} | {row['outputs']} | {row['architecture']} | {row['parameter_count']} | {row['status']} |"
        for row in rows
    )
    return f"""# 分层 Vehicle/Roadside Dreamer 完整模型诊断报告

## 结论先行

当前不是一套已经训练完成的“VLM + Diffusion + 双 Dreamer 在线控制系统”。已完成并冻结的是 M7.5 规则权威链路和 Vehicle World Model；Vehicle 双 Actor/ValueStack 已实现但 D6 重新接入 gate 仍未通过。Roadside Replay、Roadside 官方 DreamerV3 世界模型单批次接口、JAX Diffusion 和 masked Actor/Value 代码已经完成，但 Roadside 世界模型尚未正式训练，因此 posterior latent、候选相位 Diffusion 数据、Diffusion checkpoint 和 Roadside Actor checkpoint 均不存在。SUMO shadow/online 仍被正确禁止。

当前实验没有继续推进的直接原因不是地图、Replay 泄漏或 SafetyGate，而是两个并行阻塞：

1. Vehicle D6 在 60/100 updates 提前停止，seed42 raw MAE 从 {vehicle.get('validation_raw_mae_initial')} 上升到 {vehicle.get('validation_raw_mae_final')}。D6R 又发现历史 D5B/D6 的 CE/total loss 和 bootstrap ratio 命名口径不一致；代码口径和逐步 imagination mask 已修复并通过 0-update 接口审计，但控制性 D6 尚未重跑。
2. Roadside 分支只有 1-update 世界模型接口验收，尚无正式 best checkpoint。没有可信 Roadside posterior latent，就不能科学训练候选相位条件 Diffusion 和 Roadside Actor。

## 控制逻辑

```text
SUMO state reader
  -> M7.5 legal CandidateGenerator / HDVLawPolicy
  -> candidate phases
  -> Roadside RSSM latent
  -> phase-conditioned Diffusion risk forecast
  -> M7.5 legal filter + Diffusion hard-risk filter
  -> masked Roadside Actor selects phase
  -> existing GrantManager issues grants
  -> authorized ICV TacticalActor
       WAIT  -> native SUMO/SUMOWaitController
       ENTER -> MotionActor -> existing SafetyGate -> execute or SUMO fallback
```

VLM 只输出有边界、版本化的结构化指导，下一 episode 才能生效；它不能直接选相位、发 grant、控制车辆或越过 SafetyGate。

## 模型输入、输出和结构

| 模块 | 输入 | 输出 | 结构 | 参数量 | 当前状态 |
|---|---|---|---|---:|---|
{table}

## 已完成实验结果

### Vehicle 分支

- Vehicle World Model best checkpoint: step 4750，参数 {audit['parameter_counts']['vehicle_world_model']}，Actor-Critic 时冻结。
- Vehicle-specific Value support 已解决 official `[-20,20]` support 对车辆回报范围过宽导致的 tail sensitivity。
- D5B Value-only + Slow EMA 25 updates 稳定，但 D6 Actor re-entry 在 60 updates 因 validation raw MAE 连续恶化停止。
- D6 中没有 action collapse、非法动作、World Model 更新、seed100 访问或 SafetyGate 梯度越界。
- D6R 的第一结论是 metric naming/path 不一致；这使旧 D6 不能直接作为 Actor 根因归因证据。

### Roadside 分支

- Replay V1: {audit['roadside_replay']['transition_count']} transitions，其中 train={audit['roadside_replay']['train_transition_count']}、seed42 validation={audit['roadside_replay']['validation_transition_count']}，observation=328，phase action=112。
- `minimum_phase_hold_active` 产生 {audit['roadside_replay']['minimum_hold_mask_extension_count']} 次“当前相位继续执行”合法扩展；raw candidate mask 与 execution legal mask 已分开记录。
- Roadside official JAX DreamerV3 single batch: train total loss {roadside.get('initial_train_loss')} -> {roadside.get('final_train_loss')}，validation {roadside.get('initial_validation_loss')} -> {roadside.get('final_validation_loss')}，hard errors=0。
- 这只是接口证明，不是收敛或泛化证明，checkpoint 明确没有 downstream approval。

## 当前代码和实验问题

1. **Vehicle D6 仍需控制性重跑。** 新 per-step imagination mask、straight-through one-hot、统一 CE/bootstrap 口径仅做了 0-update 审计，尚未形成 100-update PASS 证据。
2. **Roadside 世界模型未正式训练。** Diffusion 和 Roadside Actor 的科学输入依赖它，不能跳过。
3. **候选相位反事实监督缺失。** M7.5 formal logs 只记录实际执行相位。当前数据构建器可生成 behavior-phase trajectory 数据，但不能把未执行候选相位的结果当真值。训练用于所有 `P_cand` 的 risk model 前，需要 M8 反事实分支或经过严格校准的模型标签。
4. **Roadside reward 尺度风险。** 当前 train one-step reward mean 约 -10.90，delay component mean 约 -11.12，collision safety component 在零碰撞 M7.5 数据中恒为 0。正式 Actor 训练前必须审计 reward/return support 和安全风险标签覆盖；不能直接用 imagined return 选 checkpoint。
5. **Diffusion 并不替换 RSSM。** 它目前是候选相位条件风险模型。把它改成 RSSM 替代品会破坏现有 checkpoint 和高频状态估计链路。
6. **VLM 尚无模型。** 当前只有安全接口。必须先构造长尾数据和独立评估，不应让未经验证的 VLM 在线改 reward。

## 建议的唯一执行顺序

1. 用当前修复后的统一评估路径重跑 Vehicle D6 100-update gate；失败则继续固定 latent/trajectory 分解，不进入 SUMO。
2. 对 Roadside World Model 做 small-subset，然后 full-offline，seed42 只验证；取得明确 `approved_for_downstream=true` 的 best checkpoint。
3. 导出 Roadside posterior latent，先完成 executed-phase trajectory prediction；再在 M8 生成候选相位反事实分支数据，不能把未执行相位伪装为标签。
4. 训练并校准 Diffusion，要求 collision probability 有可靠性曲线/校准误差和 OOD 拒绝策略。
5. 训练 Roadside masked Actor/Value，并按 Value validation、phase diversity、risk/support、hard errors 联合选 checkpoint。
6. Vehicle D6 和 Roadside/ Diffusion gates 全部通过后，只进入 read-only SUMO shadow；online 仍需单独批准。

## 激活门槛

- Vehicle D6 100 updates 完整通过，seed42 raw MAE 无连续三点恶化。
- Roadside World Model full-offline validation 稳定并显式批准下游使用。
- Diffusion 数据含合法的候选相位结果来源，seed100=0，概率经过校准，OOD 失败关闭。
- Roadside Actor 无相位坍缩，非法相位概率=0。
- Tactical/Motion 无动作坍缩，WAIT 与 SafetyGate-denied Motion gradient=0。
- World Models update count=0（Actor-Critic 阶段），所有 hard errors=0。
- 最终 seed100 只在所有开发 gate 锁定后使用一次。

## 验证结果

- 完整测试：{audit.get('verification', {}).get('passed', 'unknown')} passed，{audit.get('verification', {}).get('failed', 'unknown')} failed。
- Roadside World Model GPU smoke：1 update，hard errors=0；该结果不等于 full-offline 模型通过。

## 诊断位置

- 本报告：`outputs/hierarchical_dreamer/implementation_audit/hierarchical_model_diagnostic_report_zh.md`
- 状态 JSON：`outputs/hierarchical_dreamer/status/architecture_status.json`
- Roadside Replay：`outputs/hierarchical_dreamer/roadside_replay_v1/manifest.json`
- Roadside WM 单批次：`outputs/hierarchical_dreamer/roadside_world_model_single_batch/run_manifest.json`
- Vehicle D6：`outputs/vehicle_dreamer/m8c_d6_vehicle_support_actor_critic_100_smoke/d6_gate.json`
- Vehicle D6R：`outputs/vehicle_dreamer/m8c_d6r_actor_reentry_decomposition_audit/run_manifest.json`
"""


def _checkpoint_parameter_count(path: Path, *, key: str) -> int:
    if not Path(path).is_file():
        return 0
    try:
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
    except ModuleNotFoundError:
        # Architecture status must remain available in lightweight environments
        # that do not have every training-only checkpoint dependency installed.
        return 0
    tree = payload.get(key, {})
    return int(sum(np.asarray(value).size for value in _leaves(tree)))


def _leaves(value: Any):
    if isinstance(value, dict):
        for child in value.values():
            yield from _leaves(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _leaves(child)
    elif hasattr(value, "shape"):
        yield value


def _json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else {}


def _nested(payload: dict[str, Any], first: str, second: str) -> Any:
    value = payload.get(first, {})
    return value.get(second) if isinstance(value, dict) else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
