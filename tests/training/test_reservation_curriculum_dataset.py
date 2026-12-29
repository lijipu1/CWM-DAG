from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.training import reservation_curriculum_dataset as dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FakeRunner:
    supervisors: list[dataset.TrainingSupervisor] = []
    config_paths: list[Path] = []

    def __init__(self, _project_root: Path) -> None:
        pass

    def run(
        self,
        _config_path: Path,
        *,
        supervisor: dataset.TrainingSupervisor,
    ) -> dict[str, object]:
        self.supervisors.append(supervisor)
        self.config_paths.append(_config_path)
        return {
            "hard_counters": {},
            "sumo_warning_counts": {},
            "surrogate_safety": {
                "geometry_validation_available": True,
                "icv_involved_critical_encounter_count": 0,
            },
            "measurement_metrics": {},
        }


def test_reservation_corpus_forwards_diagnostic_wait_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _FakeRunner.supervisors = []
    _FakeRunner.config_paths = []
    monkeypatch.setattr(dataset, "RuleEpisodeRunner", _FakeRunner)
    monkeypatch.setattr(
        dataset,
        "STAGE_CONFIGS",
        {5: PROJECT_ROOT / "configs/curriculum/stage_5_fixed_50.yaml"},
    )

    dataset.generate_reservation_curriculum_corpus(
        project_root=tmp_path,
        output_root=tmp_path / "outputs",
        stage_ids=(5,),
        seeds=(42,),
        orderings=("earliest_arrival",),
        maximum_icv_wait_seconds=90.0,
        maximum_safe_gap_preemptions_per_vehicle=0,
    )

    assert len(_FakeRunner.supervisors) == 1
    assert _FakeRunner.supervisors[0].config.maximum_icv_wait_seconds == 90.0
    config = yaml.safe_load(
        _FakeRunner.config_paths[0].read_text(encoding="utf-8")
    )
    assert (
        config["rule_baseline"]["overrides"]["coordination"][
            "maximum_safe_gap_preemptions_per_vehicle"
        ]
        == 0
    )


def test_reservation_corpus_rejects_nonpositive_wait_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="maximum_icv_wait_seconds"):
        dataset.generate_reservation_curriculum_corpus(
            project_root=PROJECT_ROOT,
            output_root=tmp_path,
            stage_ids=(5,),
            seeds=(42,),
            orderings=("earliest_arrival",),
            maximum_icv_wait_seconds=0.0,
        )
