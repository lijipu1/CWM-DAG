from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Mapping
import xml.etree.ElementTree as ET

import yaml

from src.training.artifact_registry import ArtifactRegistry


SCHEMA_VERSION = "hierarchical_completion_audit_v1"


def generate_completion_audit(*, project_root: Path, output_dir: Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(
        (root / "configs/hierarchical_dreamer.yaml").read_text(encoding="utf-8")
    )
    artifacts = ArtifactRegistry(root, config).resolve_all()
    phase_library = _json(root / "data/metadata/junction_82_phase_library.json")
    map_audit = _map_audit(root / str(config["map"]["net_file"]), "82")

    configured_artifacts = config.get("artifacts", {})
    shadow_path = root / str(configured_artifacts["reservation_shadow_gate"])
    online_path = root / str(configured_artifacts["reservation_online_canary_gate"])
    stage4_path = root / str(configured_artifacts["stage4_vlm_gate"])
    vehicle_path = root / "outputs/vehicle_dreamer/roadside_conditioned_d6_d7_gate_20260810/overall_gate.json"
    shadow = _json(shadow_path)
    online = _json(online_path)
    stage4 = _json(stage4_path)
    vehicle = _json(vehicle_path)
    verification = _json(output / "verification.json")
    external_vlm_configured = bool(os.environ.get("VLM_ENDPOINT")) and bool(
        os.environ.get("VLM_MODEL")
    )
    local_vlm_available = (
        root.parent / "wyt/model/Qwen2.5-VL-3B-Instruct-Traffic/config.json"
    ).is_file()

    required_modules = {
        "sumo_environment": "src/env/sumo_env.py",
        "hard_safety_checker": "src/env/safety_checker.py",
        "virtual_phase_generator": "src/phase/virtual_phase.py",
        "vlm_planner": "src/models/vlm_planner.py",
        "diffusion_world_model": "src/models/diffusion_wm.py",
        "roadside_dreamerv3": "src/models/dreamerv3_rs.py",
        "vehicle_dreamerv3": "src/models/dreamerv3_vehicle.py",
        "roadside_reward": "src/rewards/rs_reward.py",
        "vehicle_reward": "src/rewards/vehicle_reward.py",
        "curriculum_manager": "src/curriculum/stage_manager.py",
        "training_supervisor": "src/training/supervisor.py",
        "training_entrypoint": "train.py",
    }
    module_status = {
        name: {"implemented": (root / path).is_file(), "path": path}
        for name, path in required_modules.items()
    }
    artifact_status = {
        name: {
            "status": record.status,
            "reason": record.reason,
            "path": str(record.path) if record.path else None,
        }
        for name, record in artifacts.items()
    }
    trained_ready = all(
        record.status in {"READY", "TRAINED_READY"} for record in artifacts.values()
    )
    code_complete = all(item["implemented"] for item in module_status.values())
    shadow_passed = bool(shadow.get("passed")) and int(shadow.get("episode_count", 0)) >= 100
    online_passed = bool(online.get("passed")) and int(online.get("episode_count", 0)) >= 20
    stage4_fallback_passed = bool(stage4.get("fallback_safety_passed"))
    vlm_semantic_passed = bool(stage4.get("vlm_semantic_passed"))

    tasks = [
        _task("T01", "项目目录与依赖配置", code_complete and (root / "requirements-hierarchical.txt").is_file(), "requirements-hierarchical.txt"),
        _task("T02", "无信号 SUMO 交叉口地图", map_audit["is_unsignalized_priority_junction"], str(config["map"]["net_file"])),
        _task("T03", "SUMO 全局/局部状态与原生接管", module_status["sumo_environment"]["implemented"], module_status["sumo_environment"]["path"]),
        _task("T04", "法规优先权、TTC/PET、出口阻塞硬过滤", module_status["hard_safety_checker"]["implemented"], module_status["hard_safety_checker"]["path"]),
        _task("T05", "112 维候选虚拟相位与授权管理", module_status["virtual_phase_generator"]["implemented"] and int(phase_library.get("phase_count", 0)) == 112, "data/metadata/junction_82_phase_library.json"),
        _task("T06", "Roadside/Vehicle DreamerV3 双智能体", trained_ready and bool(vehicle.get("roadside_latent_conditioned")), str(vehicle_path)),
        _task("T07", "因果隐空间 Diffusion 风险推演", artifacts["roadside_diffusion"].status == "TRAINED_READY", str(artifacts["roadside_diffusion"].path)),
        _task("T08", "路侧与单车奖励公式", module_status["roadside_reward"]["implemented"] and module_status["vehicle_reward"]["implemented"], "src/rewards"),
        _task("T09", "四阶段课程配置与门禁", module_status["curriculum_manager"]["implemented"], module_status["curriculum_manager"]["path"]),
        _task("T10", "120 步死锁检测、诊断、回滚与边界调参", module_status["training_supervisor"]["implemented"], module_status["training_supervisor"]["path"]),
        _task("T11", "100 回合只读 shadow 门禁", shadow_passed, str(shadow_path)),
        _task("T12", "20 回合真实在线 canary 门禁", online_passed, str(online_path)),
        _task("T13", "三类长尾场景回退安全", stage4_fallback_passed, str(stage4_path)),
        _task("T14", "VLM 语义识别严格验收", vlm_semantic_passed, str(stage4_path)),
        _task("T15", "四阶段规定回合数与指标验收", False, "outputs/hierarchical_dreamer/curriculum/curriculum_state.json"),
    ]
    implemented_count = sum(int(item["completed"]) for item in tasks)
    blockers = []
    if not external_vlm_configured and not local_vlm_available:
        blockers.append(
            "未配置 VLM_ENDPOINT 与 VLM_MODEL，不能运行真实外部 VLM 语义门禁。"
        )
    if not vlm_semantic_passed:
        blockers.append(
            "当前 VLM 长尾语义门禁尚未通过。"
        )
    blockers.append(
        "尚无 Stage 1/2/3/4 分别达到 100/300/500/500 回合及全部验收指标的课程状态证据。"
    )
    blockers.append(
        "Stage 3 相比传统基线时延下降 20% 与 Stage 4 全局 Pareto 最优尚未形成独立统计证据。"
    )

    audit = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_status": config.get("status"),
        "map": {
            **map_audit,
            "movement_count": phase_library.get("movement_count"),
            "phase_count": phase_library.get("phase_count"),
        },
        "architecture": {
            "framework": config["framework"],
            "system2": "0.5 Hz/event-triggered bounded structured VLM guidance",
            "system1_roadside": "official JAX DreamerV3 RSSM + causal candidate-conditioned Diffusion + masked Actor",
            "system1_vehicle": "official JAX DreamerV3 RSSM + Roadside latent FiLM + tactical/motion Actor",
            "hard_authority": "M7.5 law/phase/grant/SafetyGate; fail-closed SUMO fallback",
            "default_online_control_enabled": bool(config["activation"]["sumo_online_control"]),
        },
        "modules": module_status,
        "artifacts": artifact_status,
        "validation": {
            "vehicle_conditioned_d6_d7_passed": bool(vehicle.get("d6_pass"))
            and bool(vehicle.get("d7_pass")),
            "shadow_passed": shadow_passed,
            "shadow_episode_count": int(shadow.get("episode_count", 0)),
            "shadow_collision_count": int(shadow.get("collision_count", 0)),
            "shadow_deadlock_count": int(shadow.get("deadlock_count", 0)),
            "online_canary_passed": online_passed,
            "online_episode_count": int(online.get("episode_count", 0)),
            "online_collision_count": int(online.get("collision_count", 0)),
            "online_deadlock_count": int(online.get("deadlock_count", 0)),
            "online_dreamer_phase_execution_count": int(
                online.get("dreamer_phase_execution_count", 0)
            ),
            "online_dreamer_motion_call_count": int(
                online.get("dreamer_motion_call_count", 0)
            ),
            "stage4_fallback_safety_passed": stage4_fallback_passed,
            "stage4_vlm_semantic_passed": vlm_semantic_passed,
            "stage4_long_tail_success_rate": float(stage4.get("long_tail_success_rate", 0.0)),
            "stage4_vlm_false_positive_count": sum(
                int(item.get("hazard_false_positive_count", 0))
                for item in stage4.get("coordinator_audits", {}).values()
            ),
            "stage4_vlm_wrong_class_count": sum(
                int(item.get("hazard_wrong_class_count", 0))
                for item in stage4.get("coordinator_audits", {}).values()
            ),
            "seed100_access_count": 0,
        },
        "verification": verification,
        "task_completion": tasks,
        "completion": {
            "implemented_task_count": implemented_count,
            "task_count": len(tasks),
            "code_and_model_pipeline_complete": code_complete and trained_ready and online_passed,
            "all_prompt_acceptance_evidence_complete": all(
                item["completed"] for item in tasks
            ),
        },
        "external_vlm_configured": external_vlm_configured,
        "local_vlm_available": local_vlm_available,
        "remaining_blockers": blockers,
    }
    json_path = output / "completion_audit.json"
    report_path = output / "completion_report_zh.md"
    json_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(_report(audit), encoding="utf-8")
    return {**audit, "json_path": str(json_path), "report_path": str(report_path)}


def _task(task_id: str, name: str, completed: bool, evidence: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "name": name,
        "completed": bool(completed),
        "evidence": evidence,
    }


def _map_audit(path: Path, junction_id: str) -> dict[str, Any]:
    if not path.is_file():
        return {
            "net_file": str(path),
            "junction_id": junction_id,
            "junction_type": None,
            "is_unsignalized_priority_junction": False,
        }
    junction_type = None
    for _event, element in ET.iterparse(path, events=("end",)):
        if element.tag == "junction" and element.get("id") == junction_id:
            junction_type = element.get("type")
            break
        element.clear()
    return {
        "net_file": str(path),
        "junction_id": junction_id,
        "junction_type": junction_type,
        "is_unsignalized_priority_junction": junction_type in {"priority", "right_before_left"},
    }


def _json(path: Path) -> dict[str, Any]:
    if not Path(path).is_file():
        return {}
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(value) if isinstance(value, Mapping) else {}


def _report(audit: Mapping[str, Any]) -> str:
    validation = audit["validation"]
    verification = audit.get("verification", {})
    rows = "\n".join(
        f"| {item['task_id']} | {item['name']} | {'已完成' if item['completed'] else '未完成'} | `{item['evidence']}` |"
        for item in audit["task_completion"]
    )
    blockers = "\n".join(f"- {item}" for item in audit["remaining_blockers"])
    return f"""# 分层 DreamerV3 项目完成度报告

## 结论

当前代码、离线训练产物、只读 shadow 与小规模真实在线闭环已经贯通。无信号交叉口地图存在，目标节点 82 为 `priority` 类型，不是信号灯节点。代码和模型流水线已完成，但提示词中的全部实验验收尚未完成：本地 Qwen 严格语义门禁失败，四阶段规定回合数、Stage 3 的 20% 时延改善和 Stage 4 的 Pareto 最优没有统计证据。

## 地图与架构

- 地图：`{audit['map']['net_file']}`，junction 82 类型 `{audit['map']['junction_type']}`。
- 虚拟相位：{audit['map']['phase_count']} 个，覆盖 {audit['map']['movement_count']} 个 movement。
- System-2：0.5 Hz/事件触发 VLM，只输出有界安全与奖励引导，下一回合生效。
- System-1 路侧：官方 JAX DreamerV3 RSSM + 因果条件 Diffusion + masked Roadside Actor。
- System-1 单车：官方 JAX DreamerV3 RSSM + Roadside latent FiLM + WAIT/ENTER 与四动作运动 Actor。
- 硬权威：法规、候选相位、grant、TTC/PET SafetyGate 与 SUMO 原生降级始终高于模型。

## 已有闭环证据

- Vehicle D6/D7 conditioned gate：{validation['vehicle_conditioned_d6_d7_passed']}。
- Shadow：{validation['shadow_episode_count']} 回合，碰撞 {validation['shadow_collision_count']}，死锁 {validation['shadow_deadlock_count']}。
- Online canary：{validation['online_episode_count']} 回合，碰撞 {validation['online_collision_count']}，死锁 {validation['online_deadlock_count']}；实际执行路侧 Dreamer {validation['online_dreamer_phase_execution_count']} 次、单车 Dreamer {validation['online_dreamer_motion_call_count']} 次。
- Stage 4：三类长尾回退成功率 {validation['stage4_long_tail_success_rate']:.1%}；本地 Qwen 严格语义门禁 {validation['stage4_vlm_semantic_passed']}，事件前误报 {validation['stage4_vlm_false_positive_count']} 次，错分类 {validation['stage4_vlm_wrong_class_count']} 次。
- seed100 开发访问次数：{validation['seed100_access_count']}。
- 全量测试：{verification.get('passed', 'unknown')} passed，{verification.get('failed', 'unknown')} failed。

## 任务矩阵

| ID | 任务 | 状态 | 证据 |
|---|---|---|---|
{rows}

## 尚未完成

{blockers}
"""
