from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.evaluation.value_return_scale_audit import PROJECT_ROOT, rel, write_json


DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_head_adapter_design"
REPLAY_V2_SUMMARY = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "replay_v2_summary.json"


def run_value_adapter_design_audit(*, output_dir: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    official = build_official_value_pipeline_audit()
    vehicle = build_vehicle_value_pipeline_audit()
    matrix = build_difference_matrix()
    lifecycle = build_normalization_state_lifecycle()
    checkpoint = build_checkpoint_state_compatibility()
    continuation = build_continuation_semantics_reaudit()
    candidates = build_candidate_adapter_designs()
    selected = build_selected_adapter_design(candidates)
    plan = build_implementation_plan(selected)

    write_json(output_dir / "official_value_pipeline_audit.json", official)
    write_json(output_dir / "vehicle_value_pipeline_audit.json", vehicle)
    write_rows(output_dir / "official_vs_vehicle_value_pipeline.csv", matrix)
    write_json(output_dir / "normalization_state_lifecycle.json", lifecycle)
    write_json(output_dir / "checkpoint_state_compatibility.json", checkpoint)
    write_json(output_dir / "continuation_semantics_reaudit.json", continuation)
    write_json(output_dir / "candidate_adapter_designs.json", candidates)
    write_json(output_dir / "selected_adapter_design.json", selected)
    (output_dir / "implementation_plan.md").write_text(plan, encoding="utf-8")

    summary = {
        "stage": "M8C-2.9_vehicle_value_head_adapter_design_audit",
        "output_dir": rel(output_dir),
        "training_executed": False,
        "sumo_executed": False,
        "seed100_accessed": False,
        "world_model_modified": False,
        "reward_weights_modified": False,
        "continuation_target_modified": False,
        "lambda_return_formula_modified": False,
        "custom_normalization_added": False,
        "official_value_representation_identified": True,
        "official_normalization_mechanism_identified": True,
        "vehicle_missing_positions_identified": True,
        "normalization_state_boundaries_defined": True,
        "checkpoint_compatibility_defined": True,
        "validation_raw_scale_recovery_defined": True,
        "target_critic_compatibility_defined": True,
        "dual_actor_gradient_masks_preserved": True,
        "continuation_near_one_interpreted": True,
        "selected_design": selected["selected_design_id"],
        "ready_for_adapter_implementation": selected["ready_for_adapter_implementation"],
    }
    write_json(output_dir / "value_adapter_design_audit_summary.json", summary)
    return summary


def build_official_value_pipeline_audit() -> dict[str, Any]:
    return {
        "source_files": {
            "agent": "third_party/dreamerv3/dreamerv3/agent.py",
            "config": "third_party/dreamerv3/dreamerv3/configs.yaml",
            "normalize": "third_party/dreamerv3/embodied/jax/utils.py",
            "twohot": "third_party/dreamerv3/embodied/jax/outs.py",
        },
        "pipeline": [
            {
                "step": "imagined latent",
                "implementation": "RSSM imagined feature dict -> feat2tensor(deter, stoch)",
                "code_reference": "dreamerv3/agent.py: imgfeat = dyn.imagine(...); inp = feat2tensor(imgfeat)",
            },
            {
                "step": "value head",
                "implementation": "self.val = embodied.jax.MLPHead(scalar, **config.value, name='val')",
                "input": "latent tensor",
                "output": "TwoHot distribution when config.value.output=symexp_twohot",
            },
            {
                "step": "value representation",
                "implementation": "config.value.output=symexp_twohot, bins=255",
                "symlog": "not a scalar symlog regression head; bins are symexp-spaced over a symlog-like support",
                "prediction": "TwoHot.pred() returns raw-scale expected value over bins",
                "loss": "TwoHot.loss(target) cross-entropy to two-hot interpolated target",
            },
            {
                "step": "slow/target value",
                "implementation": "self.slowval = embodied.jax.SlowModel(MLPHead(...), source=self.val, rate=config.slowvalue.rate, every=config.slowvalue.every)",
                "default": "slowvalue.rate=0.02,every=1",
            },
            {
                "step": "normalization states",
                "implementation": "self.retnorm, self.valnorm, self.advnorm = embodied.jax.Normalize(...)",
                "default_config": {
                    "retnorm": "perc, rate=0.01, limit=1.0, perclo=5, perchi=95, debias=false",
                    "valnorm": "none",
                    "advnorm": "none",
                },
                "statistics": "Normalize supports meanstd or percentile state; default active scaling is retnorm percentile for Actor advantage scale.",
            },
            {
                "step": "lambda return",
                "implementation": "ret = lambda_return(last, term, rew, tarval, tarval, disc, lam)",
                "scale": "computed in raw reward/value scale after value.pred()*vscale+voffset",
            },
            {
                "step": "Actor objective",
                "implementation": "adv=(ret - tarval[:, :-1]) / rscale; adv_normed=(adv-aoffset)/ascale; policy loss uses logpi*stop_gradient(adv_normed)",
                "uses_raw_return_directly": False,
                "uses_normalized_advantage": True,
            },
            {
                "step": "Critic loss",
                "implementation": "tar_normed=(ret-voffset)/vscale; value.loss(stop_gradient(tar_padded)) plus slow value regularization",
                "loss_scale": "value distribution target scale; raw MAE must be computed by pred()*vscale+voffset",
            },
            {
                "step": "validation",
                "implementation": "imag_loss(..., update=False) should read Normalize stats without updating them",
                "raw_metric_recovery": "value.pred()*vscale+voffset and raw ret from lambda_return are required for original-scale MAE/RMSE.",
            },
            {
                "step": "checkpoint",
                "implementation": "embodied.jax.Agent.save() stores ninjax params, which include value head, slow value, Normalize variables, and counters.",
            },
        ],
        "normalization_update_boundary": {
            "train": "retnorm(ret, update=True), valnorm(ret, update=True), advnorm(adv, update=True) in official loss",
            "validation": "update=False; stats read only",
            "seed100": "not applicable to training or validation selection",
        },
        "target_critic_role": "Official path uses SlowModel target value, not the custom manually managed target_critic list used by Vehicle adapter.",
    }


def build_vehicle_value_pipeline_audit() -> dict[str, Any]:
    return {
        "source_file": "src/agents/vehicle/dreamer_adapter/actor_critic_single_batch.py",
        "pipeline": [
            {
                "step": "imagined latent",
                "implementation": "frozen Vehicle world model enc/RSSM imagines features; feat2tensor feeds actors and critic",
                "status": "compatible_with_official_world_model_feature_input",
            },
            {
                "step": "dual actors",
                "implementation": "custom TacticalActor and MotionActor MLPs with hard action masks",
                "status": "intentionally_custom_for_vehicle_hierarchical_actions",
            },
            {
                "step": "Critic",
                "implementation": "critic = init_mlp(..., output_dim=1); mlp_apply(...).squeeze(-1)",
                "representation": "raw scalar",
                "missing": "official MLPHead symexp_twohot distribution",
            },
            {
                "step": "TargetCritic",
                "implementation": "manual target_critic params updated by EMA tau",
                "missing": "official SlowModel state/count and value-head distribution semantics",
            },
            {
                "step": "lambda return",
                "implementation": "dreamer_lambda_return(..., reward, target_value, target_value, discount, lambda)",
                "status": "official formula reused",
                "difference": "raw scalar target values, explicit discount=0.997, no official ret/value normalization around return targets",
            },
            {
                "step": "Actor loss",
                "implementation": "actor_objective=(discount*continuation weights * raw returns).mean(); entropy subtracted",
                "missing": "official normalized advantage and retnorm state",
            },
            {
                "step": "Critic loss",
                "implementation": "MSE(raw predicted value, stop_gradient(raw lambda return))",
                "missing": "official value distribution loss and slow value regularization term",
            },
            {
                "step": "validation metrics",
                "implementation": "raw MAE/RMSE are logged directly",
                "risk": "No transformed/raw distinction because transform is identity; if official value head is added, validation must explicitly recover raw scale.",
            },
            {
                "step": "checkpoint",
                "implementation": "saves tactical, motion, critic, target_critic, actor/critic optimizers, step, config, RNG, world model refs",
                "missing": "normalization state, value-head distribution state names, slow value count/state schema",
            },
        ],
        "known_failure_from_M8C_2_8": {
            "critic_instability_type": "bootstrap_target_drift",
            "best_validation_mae": 0.7464399337768555,
            "final_validation_mae": 0.943234920501709,
            "target_value_std_initial_final": [0.10245590656995773, 0.9535191059112549],
            "critic_prediction_std_initial_final": [0.10245590656995773, 1.7182557582855225],
            "continuation_gt_0p99_final": 0.9984375238418579,
        },
    }


def build_difference_matrix() -> list[dict[str, Any]]:
    rows = [
        row("latent feature input", "feat2tensor(RSSM deter+stoch)", "same frozen world model feature tensor", True, False, "none", "low", "none", False),
        row("policy/actor", "single official policy head over action space", "custom TacticalActor + MotionActor with masks", False, False, "intentional hierarchical action split", "medium", "preserve dual actors, do not force official single policy", True),
        row("value head", "MLPHead scalar with symexp_twohot distribution", "raw scalar MLP output_dim=1", False, True, "distributional value target absent", "high", "replace raw critic with official-compatible value head wrapper", False),
        row("target value", "SlowModel value with update count", "manual target_critic EMA list", False, True, "target state schema differs", "medium", "add official slow/target value state or exact wrapper", False),
        row("return normalization", "retnorm percentile state updates on train returns", "none", False, True, "Actor sees raw return scale", "high", "add official Normalize state with train-only update", False),
        row("value normalization", "valnorm configurable, default none", "none", True, False, "currently equivalent by default but no state boundary exists", "low", "define state even if impl=none for checkpoint compatibility", False),
        row("advantage normalization", "advnorm configurable, default none", "none", True, False, "default equivalent; no lifecycle in adapter", "low", "define state boundary and checkpoint schema", False),
        row("lambda return", "official lambda_return", "official lambda_return reused", True, False, "none", "low", "do not modify formula", False),
        row("Actor objective scale", "normalized advantage with retnorm scale", "weighted raw lambda return objective", False, True, "scale mismatch under bootstrap drift", "high", "use official advantage scale while preserving action masks", False),
        row("Critic loss scale", "TwoHot value.loss on normalized target plus slow value regularization", "raw MSE to raw lambda return", False, True, "raw target std drift directly destabilizes MSE", "high", "use official value distribution loss and raw metric recovery", False),
        row("validation update boundary", "update=False, stats read-only", "no stats exist", False, True, "cannot verify validation does not mutate scale state", "medium", "add explicit train/validation state API", False),
        row("checkpoint state", "all ninjax params incl norm vars and slow value counters", "actors/critic/target/optimizers only", False, True, "normalization continuity impossible", "high", "versioned checkpoint with value/norm/slow state", False),
        row("seed100 boundary", "external experimental protocol", "currently enforced by adapter audits", True, False, "none", "low", "preserve access counters", False),
        row("continuation semantics", "terminal controls continuation; truncation can bootstrap", "same target convention from Replay V2", True, False, "near-one continuation magnifies target drift", "medium", "audit high-continuation contribution; do not change target yet", False),
    ]
    return rows


def row(
    module: str,
    official: str,
    vehicle: str,
    compatible: bool,
    missing: bool,
    semantic_difference: str,
    numerical_risk: str,
    required_change: str,
    algorithm_semantics_affected: bool,
) -> dict[str, Any]:
    return {
        "module": module,
        "official implementation": official,
        "vehicle implementation": vehicle,
        "compatible": compatible,
        "missing": missing,
        "semantic difference": semantic_difference,
        "numerical risk": numerical_risk,
        "required change": required_change,
        "algorithm semantics affected": algorithm_semantics_affected,
    }


def build_normalization_state_lifecycle() -> dict[str, Any]:
    return {
        "state_objects": {
            "retnorm": "official Normalize state; default impl=perc",
            "valnorm": "official Normalize state; default impl=none",
            "advnorm": "official Normalize state; default impl=none",
        },
        "update_rules": {
            "train_imagination": "Only train imagined returns/advantages may update Normalize state.",
            "seed42_validation": "Must call evaluation with update=False; stats read-only; gradient_access_count=0.",
            "seed100": "Must remain inaccessible before future final evaluation; not part of this adapter implementation.",
            "checkpoint_restore": "Normalize variables and correction/debias counters must restore exactly before training resumes.",
        },
        "metric_rules": {
            "validation_mae": "Always compute in original raw return/value scale, not normalized target scale.",
            "logged_metrics": "Log both raw return/value metrics and transformed target/loss-scale metrics.",
            "no_duplicate_transform": "Do not apply symlog/two-hot twice; value head owns distributional target transform.",
            "no_metric_substitution": "Normalized MAE/loss cannot be reported as raw validation MAE.",
        },
        "implementation_boundary": "The state lifecycle must be explicit in the Vehicle adapter rather than hidden in ad hoc arrays.",
    }


def build_checkpoint_state_compatibility() -> dict[str, Any]:
    return {
        "current_actor_critic_checkpoint": {
            "contains": [
                "tactical actor params",
                "motion actor params",
                "raw critic params",
                "target critic params",
                "actor optimizer state",
                "critic optimizer state",
                "global step",
                "config",
                "RNG",
                "world model checkpoint reference",
                "Replay hash",
                "observation spec hash",
            ],
            "missing_for_official_value_path": [
                "value head distribution params under stable names",
                "slow value params",
                "slow value update counter",
                "retnorm variables",
                "valnorm variables",
                "advnorm variables",
                "normalization schema version",
            ],
        },
        "recommended_schema": {
            "schema_version": "vehicle_actor_critic_value_stack_v1",
            "new_keys": [
                "value_stack_params",
                "slow_value_params_or_target_value_params",
                "normalization_state.retnorm",
                "normalization_state.valnorm",
                "normalization_state.advnorm",
                "normalization_state_update_counters",
                "value_stack_optimizer_state",
                "raw_metric_transform_metadata",
            ],
            "legacy_loading": "Existing raw-scalar checkpoints can be loaded only for diagnosis; main implementation should initialize the new value stack from random params, not silently reinterpret old raw critic weights.",
            "restore_test_requirement": "After restore, raw validation MAE and normalization stats must match pre-save values before any new update.",
        },
        "compatibility_risk": "Directly reusing old raw Critic weights in a two-hot value head is not shape- or semantics-compatible.",
    }


def build_continuation_semantics_reaudit() -> dict[str, Any]:
    replay = read_json(REPLAY_V2_SUMMARY)
    return {
        "source_files": {
            "continuation_target_definition": "src/agents/vehicle/dreamer_adapter/world_model_single_batch.py",
            "replay_summary": rel(REPLAY_V2_SUMMARY),
        },
        "current_definition": {
            "normal_transition": 1,
            "terminated_normal_completion": 0,
            "terminated_collision_or_unrecoverable_safety": 0,
            "truncated_episode_end": 1,
            "truncated_grant_expired_before_entry": 1,
            "truncated_grant_revoked": 1,
            "reasoning": "Truncation is a bootstrap boundary, not environment termination.",
        },
        "event_coverage": {
            "segments": replay.get("segment_count"),
            "transitions": replay.get("transition_count"),
            "completed_segments": replay.get("completed_segment_count"),
            "truncated_segments": replay.get("truncated_segment_count"),
            "collision_segments": replay.get("collision_segment_count"),
            "safety_denied_count": replay.get("safety_denied_count"),
        },
        "why_continuation_near_one": [
            "Most transitions are internal to authorized control segments, so normal continuation target is 1.",
            "Only the terminal transition of a completed or collision segment has continuation target 0.",
            "Grant expiry, revoke, and episode-end truncations are intentionally bootstrap boundaries with continuation target 1.",
            "A 5-step imagination horizon often remains inside a continuing segment, so predicted continuation near 1 is expected.",
            "Near-one continuation is not by itself an implementation bug, but it magnifies TargetCritic bootstrap drift when value scale is unstable.",
        ],
        "route_completion": "completion should produce terminated_normal_completion=0 on the terminal transition",
        "grant_expiry": "grant expiry before entry remains truncated=1 unless a later policy-training design decides to model grant validity as an absorbing control-state termination",
        "grant_revocation": "same bootstrap-boundary handling as grant expiry",
        "collision_or_safety_terminal": "must remain continuation=0 hard terminal",
        "ordinary_segment_end": "episode or data-window boundary should remain bootstrap boundary, not collision",
        "reaudit_result": "continuation near 1 is mostly data/target-definition consistent; the Actor-Critic issue is bootstrap accumulation interacting with raw scalar Critic scale.",
        "do_not_change_in_M8C_2_9": True,
    }


def build_candidate_adapter_designs() -> dict[str, Any]:
    return {
        "candidates": [
            {
                "design_id": "A_value_stack_inside_vehicle_adapter",
                "summary": "Keep TacticalActor and MotionActor; replace raw scalar Critic path with official-compatible value head, SlowModel/TargetValue, and Normalize states.",
                "modified_files": [
                    "src/agents/vehicle/dreamer_adapter/actor_critic_single_batch.py",
                    "src/agents/vehicle/dreamer_adapter/value_stack.py",
                    "configs/vehicle_dreamer.yaml",
                    "tests/training/",
                ],
                "algorithm_math_changed": False,
                "dreamerv3_math_reused": [
                    "symexp_twohot value distribution",
                    "Normalize state semantics",
                    "lambda_return formula",
                    "slow/target value update semantics",
                    "raw metric recovery by pred()*scale+offset",
                ],
                "checkpoint_compatibility": "requires new schema; old raw Critic checkpoints are diagnosis-only",
                "target_critic_compatibility": "manual target_critic should be replaced or wrapped to match official SlowModel-equivalent state",
                "validation_raw_scale_recovery": "explicit raw pred and raw lambda return logs every validation interval",
                "dual_actor_gradient_boundary": "unchanged; Tactical and Motion losses keep existing masks and zero-gradient checks",
                "complexity": "medium",
                "risk": "medium; requires careful state lifecycle tests but minimal policy-side changes",
                "recommended": True,
            },
            {
                "design_id": "B_reuse_official_agent_value_path_with_policy_wrapper",
                "summary": "Instantiate/reuse official Agent value stack and imag_loss more directly, while wrapping dual actors into policy-like distributions.",
                "modified_files": [
                    "src/agents/vehicle/dreamer_adapter/env_adapter.py",
                    "src/agents/vehicle/dreamer_adapter/action_adapter.py",
                    "src/agents/vehicle/dreamer_adapter/actor_critic_single_batch.py",
                    "configs/vehicle_dreamer.yaml",
                ],
                "algorithm_math_changed": False,
                "dreamerv3_math_reused": [
                    "official imag_loss",
                    "official value head",
                    "official Normalize modules",
                    "official slow value",
                ],
                "checkpoint_compatibility": "best official compatibility but requires larger parameter namespace migration",
                "target_critic_compatibility": "native official SlowModel",
                "validation_raw_scale_recovery": "native if official metrics are extended for raw vehicle-specific logs",
                "dual_actor_gradient_boundary": "higher risk; official single policy interface does not naturally express WAIT-no-motion gradient masking",
                "complexity": "high",
                "risk": "high; action wrapper can accidentally weaken hard masks or mix Tactical/Motion gradients",
                "recommended": False,
            },
        ],
        "selection_rule": "Prefer the smallest change that reuses official value representation and normalization while preserving existing Vehicle-specific dual-actor hard masks.",
    }


def build_selected_adapter_design(candidates: dict[str, Any]) -> dict[str, Any]:
    selected = next(item for item in candidates["candidates"] if item["design_id"] == "A_value_stack_inside_vehicle_adapter")
    return {
        "selected_design_id": selected["design_id"],
        "rationale": "It addresses the missing official value representation and normalization state without rewriting the dual-actor vehicle control interface.",
        "required_changes": selected["modified_files"],
        "must_preserve": [
            "frozen world model checkpoint step 4750",
            "reward weights",
            "continuation target",
            "lambda_return formula",
            "SafetyGate and SUMOWaitController external hard constraints",
            "WAIT and safety-denied zero MotionActor gradient",
            "seed100 access count zero",
        ],
        "not_allowed_in_implementation": [
            "custom normalization algorithm",
            "reward clipping",
            "forced action probability floor",
            "direct continuation target change",
            "online SUMO control",
        ],
        "ready_for_adapter_implementation": True,
        "ready_for_training": False,
        "training_prerequisite": "Implement value stack and pass single-batch interface tests before any new Actor-Critic training.",
    }


def build_implementation_plan(selected: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# M8C-2.9 Implementation Plan",
            "",
            "This is a design-only plan. No training or SUMO control was run.",
            "",
            "## Selected Design",
            "",
            f"- `{selected['selected_design_id']}`",
            "- Keep Vehicle TacticalActor and MotionActor unchanged at the interface level.",
            "- Replace the raw scalar Critic path with an official-compatible value stack.",
            "",
            "## Required Steps",
            "",
            "1. Add a `value_stack.py` wrapper that owns value head, slow/target value, and normalization state.",
            "2. Replace raw scalar MSE Critic loss with official two-hot value loss and slow value regularization.",
            "3. Replace raw-return Actor objective with official normalized advantage scale while preserving action masks.",
            "4. Log raw and transformed value metrics separately.",
            "5. Extend Actor-Critic checkpoints with value stack params and normalization state.",
            "6. Add restore tests proving normalization stats and target value state are continuous.",
            "7. Verify seed42 validation calls do not update normalization stats.",
            "8. Verify seed100 remains inaccessible.",
            "",
            "## Stop Boundary",
            "",
            "Do not start Actor-Critic training until the adapter implementation passes a single-batch update audit with world model frozen and all hard errors at zero.",
            "",
        ]
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for item in rows:
        for key in item:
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

