from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.models.joint_counterfactual_dataset_builder import (
    _emergency_deceleration_event_count,
)
from src.traffic.joint_seed_contract import (
    JOINT_RISK_V2_DESIGN_SEED,
    JOINT_RISK_V2_FORMAL_GATE_SEED,
)


JOINT_RISK_V2_EVIDENCE_SCHEMA = "joint_long_horizon_causal_risk_evidence_v2"


def audit_joint_risk_v2_evidence(
    *,
    counterfactual_branch_dir: Path,
    protocol_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    branch_dir = Path(counterfactual_branch_dir).resolve()
    protocol_path = Path(protocol_path).resolve()
    branch_manifest = _read_json(branch_dir / "manifest.json")
    protocol = _read_json(protocol_path)
    rows = _jsonl(branch_dir / "joint_counterfactual_branches.jsonl")
    group_audits = _jsonl(branch_dir / "group_audit.jsonl")
    effective_keys = {
        _audit_group_key(row)
        for row in group_audits
        if bool(row.get("effective_counterfactual"))
    }
    evidence = _evidence_from_rows(rows, effective_keys=effective_keys)

    seed_contract = protocol["seed_access_contract"]
    minimum = protocol["minimum_pre_freeze_evidence"]
    expected_seeds = tuple(int(value) for value in seed_contract["gradient_seeds"])
    observed_seeds = tuple(sorted(evidence["group_count_by_seed"]))
    checks = {
        "protocol_schema_valid": protocol.get("schema_version")
        == "joint_long_horizon_causal_risk_data_protocol_v2",
        "branch_source_approved": bool(
            branch_manifest.get("approved_for_joint_counterfactual_training")
        ),
        "branch_payload_hash_valid": _sha256(
            branch_dir / "joint_counterfactual_branches.jsonl"
        )
        == branch_manifest.get("data_sha256"),
        "group_audit_hash_valid": _sha256(branch_dir / "group_audit.jsonl")
        == branch_manifest.get("group_audit_sha256"),
        "all_gradient_seeds_present": observed_seeds == tuple(sorted(expected_seeds)),
        "design_seed_unaccessed": JOINT_RISK_V2_DESIGN_SEED not in observed_seeds,
        "formal_gate_seed_unaccessed": (
            JOINT_RISK_V2_FORMAL_GATE_SEED not in observed_seeds
        ),
        "seed100_absent": 100 not in observed_seeds,
        "minimum_effective_group_count": evidence["effective_group_count"]
        >= int(minimum["gradient_effective_group_count"]),
        "minimum_unique_target_pair_count": evidence["unique_target_pair_count"]
        >= int(minimum["gradient_unique_target_pair_count"]),
        "minimum_label_varying_group_count": evidence["label_varying_group_count"]
        >= int(minimum["gradient_label_varying_group_count"]),
        "both_causal_label_classes_present": bool(
            evidence["causal_positive_sample_count"] > 0
            and evidence["causal_negative_sample_count"] > 0
        ),
        "every_effective_group_has_multiple_plans": bool(
            evidence["minimum_alternatives_per_group"] >= 2
        ),
    }
    report = {
        "schema_version": JOINT_RISK_V2_EVIDENCE_SCHEMA,
        "counterfactual_branch_dir": str(branch_dir),
        "counterfactual_branch_manifest_sha256": _sha256(
            branch_dir / "manifest.json"
        ),
        "protocol_path": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "gradient_seeds": list(expected_seeds),
        "design_seed": JOINT_RISK_V2_DESIGN_SEED,
        "formal_gate_seed": JOINT_RISK_V2_FORMAL_GATE_SEED,
        "design_seed_access_count": 0,
        "formal_gate_seed_access_count": 0,
        "seed100_access_count": 0,
        **evidence,
        "minimum_requirements": {
            "effective_group_count": int(
                minimum["gradient_effective_group_count"]
            ),
            "unique_target_pair_count": int(
                minimum["gradient_unique_target_pair_count"]
            ),
            "label_varying_group_count": int(
                minimum["gradient_label_varying_group_count"]
            ),
            "both_causal_label_classes": bool(
                minimum["both_causal_label_classes_required_in_gradient_and_design"]
            ),
        },
        "checks": checks,
        "failed_checks": sorted(key for key, value in checks.items() if not value),
        "approved_for_design_seed_generation": all(checks.values()),
        "approved_for_binary_risk_head_training": all(checks.values()),
        "approved_for_trajectory_pet_training": bool(
            checks["branch_source_approved"]
            and checks["branch_payload_hash_valid"]
            and checks["group_audit_hash_valid"]
            and checks["all_gradient_seeds_present"]
            and checks["minimum_effective_group_count"]
            and checks["minimum_unique_target_pair_count"]
            and checks["every_effective_group_has_multiple_plans"]
        ),
        "approved_for_control": False,
    }
    if output_path is not None:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
    return report


def _evidence_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    effective_keys: set[tuple[str, int, str]],
) -> dict[str, Any]:
    grouped: dict[tuple[str, int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = _row_group_key(row)
        if key in effective_keys:
            grouped[key].append(row)
    if set(grouped) != effective_keys:
        missing = sorted(effective_keys - set(grouped))
        raise ValueError(f"Effective risk-v2 groups are missing branch rows: {missing[:3]}")

    group_seed: dict[tuple[str, int, str], int] = {}
    target_pairs: set[tuple[str, str]] = set()
    group_count_by_seed: Counter[int] = Counter()
    varying_count_by_seed: Counter[int] = Counter()
    positive_by_seed: Counter[int] = Counter()
    negative_by_seed: Counter[int] = Counter()
    absolute_positive_by_seed: Counter[int] = Counter()
    background_by_seed: Counter[int] = Counter()
    label_varying_group_count = 0
    causal_positive_count = 0
    causal_negative_count = 0
    absolute_positive_count = 0
    background_count = 0
    alternative_counts: list[int] = []
    for key, alternatives in grouped.items():
        seeds = {int(row["seed"]) for row in alternatives}
        if len(seeds) != 1:
            raise ValueError("One same-state risk-v2 group spans multiple seeds.")
        seed = seeds.pop()
        group_seed[key] = seed
        group_count_by_seed[seed] += 1
        alternative_counts.append(len(alternatives))
        pair_values = {
            tuple(sorted(str(value) for value in row["target_conflict_pair_ids"]))
            for row in alternatives
        }
        if len(pair_values) != 1 or len(next(iter(pair_values))) != 2:
            raise ValueError("Same-state risk-v2 target pair is inconsistent.")
        target_pairs.add(next(iter(pair_values)))

        emergency = [
            _emergency_deceleration_event_count(
                row.get("safety_outcome_trajectory", row["trajectory"]),
                initial_vehicles=row.get("initial_vehicles", ()),
            )
            for row in alternatives
        ]
        collision = [int(bool(row.get("collision_ids"))) for row in alternatives]
        minimum_emergency = min(emergency)
        minimum_collision = min(collision)
        labels = [
            int(
                emergency_count > minimum_emergency
                or collision_count > minimum_collision
            )
            for emergency_count, collision_count in zip(
                emergency, collision, strict=True
            )
        ]
        absolute_labels = [
            int(emergency_count > 0 or collision_count > 0)
            for emergency_count, collision_count in zip(
                emergency, collision, strict=True
            )
        ]
        backgrounds = [
            int(absolute and not attributed)
            for absolute, attributed in zip(absolute_labels, labels, strict=True)
        ]
        varying = len(set(labels)) > 1
        label_varying_group_count += int(varying)
        varying_count_by_seed[seed] += int(varying)
        causal_positive_count += sum(labels)
        causal_negative_count += len(labels) - sum(labels)
        absolute_positive_count += sum(absolute_labels)
        background_count += sum(backgrounds)
        positive_by_seed[seed] += sum(labels)
        negative_by_seed[seed] += len(labels) - sum(labels)
        absolute_positive_by_seed[seed] += sum(absolute_labels)
        background_by_seed[seed] += sum(backgrounds)

    seeds = sorted(group_count_by_seed)
    return {
        "effective_group_count": len(grouped),
        "effective_sample_count": sum(alternative_counts),
        "minimum_alternatives_per_group": min(alternative_counts, default=0),
        "unique_target_pair_count": len(target_pairs),
        "label_varying_group_count": label_varying_group_count,
        "causal_positive_sample_count": causal_positive_count,
        "causal_negative_sample_count": causal_negative_count,
        "absolute_adverse_sample_count": absolute_positive_count,
        "background_adverse_sample_count": background_count,
        "group_count_by_seed": {
            seed: group_count_by_seed[seed] for seed in seeds
        },
        "label_varying_group_count_by_seed": {
            seed: varying_count_by_seed[seed] for seed in seeds
        },
        "causal_positive_sample_count_by_seed": {
            seed: positive_by_seed[seed] for seed in seeds
        },
        "causal_negative_sample_count_by_seed": {
            seed: negative_by_seed[seed] for seed in seeds
        },
        "absolute_adverse_sample_count_by_seed": {
            seed: absolute_positive_by_seed[seed] for seed in seeds
        },
        "background_adverse_sample_count_by_seed": {
            seed: background_by_seed[seed] for seed in seeds
        },
        "causal_label_semantics": (
            "same_state_group_relative_plan_attributed_collision_or_"
            "emergency_deceleration_increment"
        ),
    }


def _row_group_key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    return (
        str(row["source_scenario_id"]),
        int(round(float(row["simulation_time"]) * 1000.0)),
        str(row["initial_state_sha256"]),
    )


def _audit_group_key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    return (
        str(row["source_scenario_id"]),
        int(row["simulation_time_milliseconds"]),
        str(row["initial_state_sha256"]),
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "JOINT_RISK_V2_EVIDENCE_SCHEMA",
    "audit_joint_risk_v2_evidence",
]
