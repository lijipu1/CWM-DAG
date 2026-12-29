from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REPLAY_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "vehicle_transitions_v2.csv"
SPLIT_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "dataset_split_manifest.json"


@dataclass(frozen=True)
class DreamerReplayAdapter:
    replay_path: Path = REPLAY_PATH
    split_path: Path = SPLIT_PATH
    sequence_length: int = 16

    def split_manifest(self) -> dict:
        return json.loads(self.split_path.read_text(encoding="utf-8"))

    def iter_rows(self, split: str | None = None, limit: int | None = None) -> Iterator[dict[str, str]]:
        allowed = None
        if split:
            manifest = self.split_manifest()["splits"][split]
            allowed = set(manifest["scenario_ids"])
        emitted = 0
        with self.replay_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if allowed is not None and row["scenario_id"] not in allowed:
                    continue
                yield row
                emitted += 1
                if limit is not None and emitted >= limit:
                    return

    def sample_sequences(self, split: str = "train", limit_rows: int = 5000) -> list[list[dict[str, str]]]:
        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in self.iter_rows(split=split, limit=limit_rows):
            if row.get("vehicle_type") == "HDV":
                raise ValueError("HDV row found in vehicle Dreamer replay.")
            if row.get("grant_flag") not in {"True", "true", "1"}:
                raise ValueError("Ungranted row found in vehicle Dreamer replay.")
            if row.get("tactical_action") == "WAIT" and row.get("motion_action") not in {"", "None", "null"}:
                raise ValueError("WAIT row contains motion_action.")
            grouped.setdefault((row["episode_id"], row["segment_id"]), []).append(row)
        sequences: list[list[dict[str, str]]] = []
        for rows in grouped.values():
            rows.sort(key=lambda item: float(item["timestep"]))
            for start in range(max(0, len(rows) - self.sequence_length + 1)):
                sequence = rows[start : start + self.sequence_length]
                self.validate_sequence(sequence)
                sequences.append(sequence)
        return sequences

    @staticmethod
    def validate_sequence(sequence: list[dict[str, str]]) -> None:
        if not sequence:
            raise ValueError("Empty sequence.")
        episodes = {row["episode_id"] for row in sequence}
        segments = {row["segment_id"] for row in sequence}
        if len(episodes) != 1:
            raise ValueError("Dreamer replay sequence crosses episode boundary.")
        if len(segments) != 1:
            raise ValueError("Dreamer replay sequence crosses segment boundary.")
