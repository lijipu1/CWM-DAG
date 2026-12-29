from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
import csv
import json

from src.replay.vehicle_transition import TRANSITION_CSV_FIELDS, VehicleTransition


@dataclass
class VehicleReplayBuffer:
    transitions: list[VehicleTransition] = field(default_factory=list)

    def add(self, transition: VehicleTransition) -> None:
        self.transitions.append(transition)

    def extend(self, transitions: Iterable[VehicleTransition]) -> None:
        for transition in transitions:
            self.add(transition)

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=TRANSITION_CSV_FIELDS)
            writer.writeheader()
            for transition in self.transitions:
                writer.writerow(transition.to_csv_row())

    @classmethod
    def load_csv(cls, path: Path) -> "VehicleReplayBuffer":
        with path.open(newline="", encoding="utf-8") as file:
            return cls([VehicleTransition.from_csv_row(row) for row in csv.DictReader(file)])

    def save_summary(self, path: Path, extra: dict | None = None) -> dict:
        summary = self.summary()
        if extra:
            summary.update(extra)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    def summary(self) -> dict:
        wait = sum(t.tactical_action == "WAIT" for t in self.transitions)
        enter = sum(t.tactical_action == "ENTER" for t in self.transitions)
        motion_zero = sum(not any(t.motion_mask) for t in self.transitions)
        motion_one = sum(any(t.motion_mask) for t in self.transitions)
        motion_counts = {name: sum(t.motion_action == name for t in self.transitions) for name in ("ACCELERATE", "KEEP", "DECELERATE", "STOP")}
        return {
            "transition_count": len(self.transitions),
            "segment_count": len({t.segment_id for t in self.transitions}),
            "independent_vehicle_count": len({t.vehicle_id for t in self.transitions}),
            "wait_sample_count": wait,
            "enter_sample_count": enter,
            "motion_mask_zero_count": motion_zero,
            "motion_mask_one_count": motion_one,
            "motion_action_counts": motion_counts,
            "safety_denied_count": sum(t.safety_denied for t in self.transitions),
            "terminated_transition_count": sum(t.terminated for t in self.transitions),
            "truncated_transition_count": sum(t.truncated for t in self.transitions),
            "collision_transition_count": 0,
        }

