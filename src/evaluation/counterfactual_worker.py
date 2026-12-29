"""Private worker for locally generated, trusted counterfactual payloads.

One fresh SUMO lifecycle per branch; never load arbitrary external pickles.
The parent simulation and its output files remain untouched.
"""
from __future__ import annotations

import json
import hashlib
from dataclasses import replace
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import cloudpickle

from src.baselines.rule_episode_runner import _libsumo_command
from src.evaluation.counterfactual_fork import (
    CounterfactualForkHook, clone_controller, reapply_traci_state,
)


def policy_frame(row):
    """Recorded online inputs/actions only; no paired labels or native outcomes."""
    return dict(time=row[0],x=row[1].tolist(),mask=row[2].tolist(),ids=row[3],
                mv=row[4].tolist(),ctrl=row[7].tolist(),action=row[5].tolist(),
                lane=row[8].tolist() if len(row)>8 else [-1]*len(row[2]))


def forecast_frames(log,start,horizon_s=8.):
    return [policy_frame(row) for row in log if start-1e-6<=row[0]<=start+horizon_s+1e-6]


def retain_policy_replay(state_directory,out,name,start):
    """Keep requested branch evidence outside disposable simulator state files."""
    identity=hashlib.sha256(name.encode()).hexdigest()[:20]
    destination=state_directory.parent/'branch_replays'/f'{start:.1f}'/identity
    if destination.exists():raise FileExistsError('Preserve existing branch replay')
    sources=[out/'runtime'/n for n in ('rl_transitions.npz','rl_vehicle_ids.json','rl_contract.json')]+[out/'tripinfo.xml']
    if any(not p.exists() for p in sources):raise ValueError('Incomplete branch replay cannot be retained as training evidence')
    destination.mkdir(parents=True)
    for path in sources:shutil.copyfile(path,destination/path.name)
    return dict(path=str(destination),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})


def main() -> None:
    source, destination = map(Path, sys.argv[1:])
    with source.open("rb") as fh:
        payload = cloudpickle.load(fh)
    import libsumo

    hook = CounterfactualForkHook(
        state_dir=source.parent, horizon_s=payload["horizon_s"],
        planner=lambda *args: [], on_result=lambda record: None,
        track=payload["track"],
    )
    record = {"fork_time": payload["start"], "branches": [],
              "backend": "isolated_restart_v1"}
    record['policy_context']=[policy_frame(row) for row in payload.get('policy_context',[])]
    for index, branch in enumerate(payload["branches"]):
        out = source.parent / "branch_outputs" / str(index)
        out.mkdir(parents=True, exist_ok=True)
        twin = clone_controller(payload["controller"])
        if twin.rl_policy is not None:
            # Capture the actual policy input after observe/_ncf_update,
            # rather than the planner's previous-decision vehicle cache.
            twin.gap_config = replace(twin.gap_config, rl_transition_log=True)
        twin.audit_dir = out / "runtime"
        command = _libsumo_command(payload["config"], out)
        command += ["--save-state.rng", "true", "--save-state.precision", "15",
                    "--precision", "15",
                    "--load-state", str(payload["state_path"])]
        libsumo.start(command)
        try:
            hook.on_start(libsumo=libsumo, controller=twin, config=payload["config"])
            reapply_traci_state(twin, libsumo)
            if branch.prepare is not None:
                branch.prepare(twin, libsumo, payload["start"])
            outcome = hook._run_branch(libsumo, twin, branch, payload["start"],
                                       payload["initial_events"])
            if twin.rl_policy is not None:
                if not twin.rl_log or abs(twin.rl_log[0][0] - payload["start"]) > 1e-6:
                    raise RuntimeError("Fork must start on the RL decision clock")
                first = twin.rl_log[0]
                observation = dict(time=first[0], x=first[1].tolist(), mask=first[2].tolist(),
                                   ids=first[3], mv=first[4].tolist(), ctrl=first[7].tolist(),
                                   lane=first[8].tolist())
                outcome['executed_first_action']=first[5].tolist()
                outcome['policy_action_trace']=[dict(time=row[0],action=row[5].tolist(),ids=row[3])
                    for row in twin.rl_log if row[0] < payload['start']+branch.meta.get('intervention_s',0)+1e-6]
                # Retain the actual 20-step world-model target after the action
                # intervention, including newcomers and departures. Reading the
                # completed log cannot affect the branch's control decisions.
                outcome['policy_forecast_trace']=forecast_frames(twin.rl_log,payload['start'])
                if "observation" in record and observation != record["observation"]:
                    raise RuntimeError("Branches received different first policy observations")
                record["observation"] = observation
            outcome.update({"name": branch.name, **branch.meta})
            record["branches"].append(outcome)
        finally:
            libsumo.close()
            twin.close()
        # Include the last integration step and arrived vehicles. Sampling
        # getTimeLoss only before simulationStep silently loses that step.
        final = {
            trip.attrib["id"]: {
                "time_loss": float(trip.attrib["timeLoss"]),
                "waiting_time": float(trip.attrib["waitingTime"]),
                "arrival": float(trip.attrib["arrival"]),
                "unfinished": float(trip.attrib["arrival"]) < 0,
            }
            for trip in ET.parse(out / "tripinfo.xml").getroot().findall("tripinfo")
        }
        expected = set(outcome["initial_time_loss"]) | set(outcome["arrived"]) | set(outcome["remaining_ids"])
        if expected - set(final):
            raise RuntimeError(f"Missing branch vehicle outcomes: {sorted(expected - set(final))}")
        outcome["final_outcomes"] = final
        outcome["added_time_loss"] = {
            vid: row["time_loss"] - outcome["initial_time_loss"].get(vid, 0.0)
            for vid, row in final.items()
        }
        if branch.meta.get('retain_policy_replay',False):
            # The normal episode runner writes replay in finalize(), after
            # SUMO and controller.close(). Closing alone does not emit it.
            # All branch decisions/outcomes above have already completed.
            twin.finalize(outcome['end_time'])
            record.setdefault('policy_replays',{})[branch.name]=retain_policy_replay(source.parent,out,branch.name,payload['start'])
        # These are branch-only SUMO files; the JSON retains branch outcomes.
        shutil.rmtree(out)
    record["branch_steps"] = hook.branch_steps
    destination.write_text(json.dumps(record) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
