from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.replay_builder import MOVEMENT_ORDER
from src.models.diffusion_dataset_builder import encode_phase_embedding, _junction_center


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a candidate-phase Diffusion dataset from causal Roadside latents"
    )
    parser.add_argument(
        "--source-branches",
        type=Path,
        default=ROOT / "outputs/hierarchical_dreamer/candidate_phase_counterfactual_v1",
    )
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_branches.resolve()
    latent_dir = args.latent_dir.resolve()
    replay_dir = args.replay_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((source / "manifest.json").read_text())
    if not source_manifest["approved_for_candidate_phase_risk_training"]:
        raise RuntimeError("Counterfactual branch source is not approved.")
    replay_manifest = json.loads((replay_dir / "manifest.json").read_text())
    latent_manifest = json.loads((latent_dir / "manifest.json").read_text())
    if latent_manifest["replay_sha256"] != replay_manifest["replay_sha256"]:
        raise RuntimeError("Roadside latent/replay hash mismatch.")
    if int(replay_manifest.get("seed100_access_count", 0)) != 0:
        raise RuntimeError("Development replay accessed held-out seed100.")
    if int(latent_manifest.get("seed100_access_count", 0)) != 0:
        raise RuntimeError("Development latent export accessed held-out seed100.")
    causal_source_latent = (
        replay_manifest.get("schema_version") == "roadside_replay_v2"
        and latent_manifest.get("schema_version")
        == "roadside_source_posterior_latent_v2"
        and latent_manifest.get("posterior_action_semantics")
        == "previous_phase_action_t_minus_1"
        and int(latent_manifest.get("current_action_in_source_latent_count", -1)) == 0
    )
    if not causal_source_latent:
        raise RuntimeError("Diffusion training requires causal Roadside Replay V2 source latents.")
    phase_ids = replay_manifest["phase_ids"]
    phase_index = {value: index for index, value in enumerate(phase_ids)}
    phase_library = {item["phase_id"]: item for item in json.loads((ROOT / "data/metadata/junction_82_phase_library.json").read_text())["phases"]}
    replay_path = _manifest_payload_path(
        replay_manifest, "replay_path", replay_dir, "roadside_replay_v2.npz"
    )
    latent_path = _manifest_payload_path(
        latent_manifest,
        "latent_path",
        latent_dir,
        "roadside_source_posterior_latent_v2.npz",
    )
    with np.load(replay_path) as archive:
        scenario_ids = archive["scenario_id"].astype(str)
        times = archive["simulation_time"].copy()
        replay_seeds = archive["seed"].copy()
    with np.load(latent_path) as archive:
        latents = archive["latent"].copy()
        latent_scenarios = archive["scenario_id"].astype(str)
        latent_times = archive["simulation_time"].copy()
    if not np.array_equal(scenario_ids, latent_scenarios) or not np.allclose(
        times, latent_times, atol=1e-6
    ):
        raise RuntimeError("Roadside replay and latent row alignment failed.")
    rows = [json.loads(line) for line in (source / "counterfactual_branches.jsonl").open()]
    config = yaml.safe_load((ROOT / "configs/hierarchical_dreamer.yaml").read_text())["diffusion"]
    count, horizon, agents, dims = len(rows), int(config["horizon"]), int(config["maximum_agents"]), int(config["trajectory_dimensions"])
    trajectory = np.zeros((count, horizon, agents, dims), np.float32)
    trajectory_mask = np.zeros((count, horizon, agents), np.float32)
    agent_mask = np.zeros((count, agents), np.float32)
    movement_index = np.full((count, agents), -1, np.int8)
    conflict_pair_mask = np.zeros((count, agents, agents), np.uint8)
    conflict_overlap_by_horizon = np.zeros((count, horizon), np.uint8)
    minimum_conflict_distance_m = np.full((count, horizon), np.inf, np.float32)
    sumo_collision_label = np.zeros(count, np.uint8)
    rssm = np.zeros((count, latents.shape[-1]), np.float32)
    phase = np.zeros((count, int(config["phase_embedding_dimension"])), np.float32)
    seeds = np.zeros(count, np.int32)
    center = _junction_center(ROOT / "data/sumo/chongqing_full.net.xml", "82")
    conflict = json.loads(
        (ROOT / "data/metadata/junction_82_conflict_matrix.json").read_text()
    )["matrix"]
    movement_lookup = {value: index for index, value in enumerate(MOVEMENT_ORDER)}
    collision_distance_m = 5.0
    for index, row in enumerate(rows):
        scenario = f"rule_formal_{row['traffic_level']}_{int(round(float(row['icv_penetration']) * 100))}_seed{row['seed']}"
        matches = np.flatnonzero(
            (scenario_ids == scenario)
            & np.isclose(times, float(row["simulation_time"]), atol=1e-5)
        )
        if len(matches) != 1:
            raise RuntimeError(f"Replay/branch alignment failed: {scenario} {row['simulation_time']}")
        replay_row = int(matches[0])
        if int(replay_seeds[replay_row]) != int(row["seed"]):
            raise RuntimeError(f"Replay/branch seed mismatch: {scenario}")
        rssm[index] = latents[replay_row]
        pid = row["candidate_phase_id"]
        phase[index] = encode_phase_embedding(pid, phase_library[pid], phase_index=phase_index[pid], phase_count=len(phase_ids), dimension=phase.shape[-1])
        ids = [item["vehicle_id"] for item in row["trajectory"][0]["vehicles"]][:agents]
        agent_mask[index, :len(ids)] = 1
        movements = [_movement_from_vehicle_id(vehicle_id) for vehicle_id in ids]
        movement_index[index, :len(ids)] = [movement_lookup[value] for value in movements]
        for left in range(len(ids)):
            for right in range(left + 1, len(ids)):
                if conflict[movements[left]][movements[right]]["conflict"]:
                    conflict_pair_mask[index, left, right] = 1
                    conflict_pair_mask[index, right, left] = 1
        for h, step in enumerate(row["trajectory"][:horizon]):
            lookup = {item["vehicle_id"]: item for item in step["vehicles"]}
            for a, vehicle_id in enumerate(ids):
                if vehicle_id not in lookup: continue
                item = lookup[vehicle_id]
                trajectory[index, h, a] = ((item["x"] - center[0]) / 100.0, (item["y"] - center[1]) / 100.0, item["speed"] / 20.0, item["acceleration"] / 10.0)
                trajectory_mask[index, h, a] = 1
            positions = {
                agent: (float(item["x"]), float(item["y"]))
                for agent, vehicle_id in enumerate(ids)
                if (item := lookup.get(vehicle_id)) is not None
            }
            distances = []
            for left in positions:
                for right in positions:
                    if left < right and conflict_pair_mask[index, left, right]:
                        delta_x = positions[left][0] - positions[right][0]
                        delta_y = positions[left][1] - positions[right][1]
                        distances.append(float(np.hypot(delta_x, delta_y)))
            if distances:
                minimum_conflict_distance_m[index, h] = min(distances)
                conflict_overlap_by_horizon[index, h] = int(min(distances) <= collision_distance_m)
        sumo_collision_label[index] = int(bool(row["collision_ids"]))
        seeds[index] = int(row["seed"])
    arrays = {
        "trajectory": trajectory,
        "rssm_latent": rssm,
        "phase_embedding": phase,
        "agent_mask": agent_mask,
        "trajectory_mask": trajectory_mask,
        "seed": seeds,
        "movement_index": movement_index,
        "conflict_pair_mask": conflict_pair_mask,
        "conflict_overlap_by_horizon": conflict_overlap_by_horizon,
        "minimum_conflict_distance_m": minimum_conflict_distance_m,
        "sumo_collision_label": sumo_collision_label,
    }
    for name, value in arrays.items():
        np.save(output / f"{name}.npy", value, allow_pickle=False)
    manifest = {
        "schema_version":"roadside_diffusion_dataset_v3_causal", "sample_count":count,
        "train_sample_count":int(np.isin(seeds,[7,13,21]).sum()), "validation_sample_count":int((seeds==42).sum()),
        "train_seeds":[7,13,21], "validation_seed":42, "seed100_access_count":0,
        "config":{"horizon":horizon,"maximum_agents":agents,"trajectory_dimensions":dims,"condition_dimension":int(rssm.shape[-1]+phase.shape[-1])},
        "label_semantics":"sumo_candidate_phase_counterfactual_branch_with_conflict_pairs",
        "approved_for_candidate_phase_risk_training":True,
        "trajectory_mask_is_temporal":True, "replay_sha256":replay_manifest["replay_sha256"],
        "latent_sha256":latent_manifest["latent_sha256"],
        "source_branch_manifest_sha256":_sha256(source / "manifest.json"),
        "causal_source_latent":True,
        "posterior_action_semantics":latent_manifest["posterior_action_semantics"],
        "current_action_in_source_latent_count":0,
        "branch_source_reused":True,
        "normalization": {
            "junction_center": list(center),
            "position_scale_meters": 100.0,
            "speed_scale_mps": 20.0,
            "acceleration_scale_mps2": 10.0,
        },
        "collision_labels": {
            "pair_source": "junction_82_conflict_matrix",
            "movement_order": list(MOVEMENT_ORDER),
            "center_distance_threshold_m": collision_distance_m,
            "conflict_overlap_positive_count": int(conflict_overlap_by_horizon.any(axis=1).sum()),
            "sumo_collision_positive_count": int(sumo_collision_label.sum()),
            "minimum_distance_available_count": int(np.isfinite(minimum_conflict_distance_m).any(axis=1).sum()),
        },
        "content_files": [f"{name}.npy" for name in sorted(arrays)],
    }
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True))
    print(json.dumps(manifest,indent=2,sort_keys=True))


def _manifest_payload_path(
    manifest: dict, key: str, parent: Path, default_name: str
) -> Path:
    value = manifest.get(key)
    candidates = []
    if value:
        path = Path(value)
        candidates.extend((path, ROOT / path, parent / path.name))
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _movement_from_vehicle_id(vehicle_id: str) -> str:
    fields = vehicle_id.rsplit("_", 2)
    if len(fields) != 3:
        raise ValueError(f"Vehicle ID does not encode a movement: {vehicle_id}")
    movement = f"{fields[-2]}_{fields[-1]}"
    if movement not in MOVEMENT_ORDER:
        raise ValueError(f"Unknown movement encoded in vehicle ID: {vehicle_id}")
    return movement


if __name__ == "__main__": main()
