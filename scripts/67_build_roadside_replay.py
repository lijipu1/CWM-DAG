from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.roadside.replay_builder import build_roadside_replay  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Roadside Replay V1 from frozen M7.5 formal logs")
    parser.add_argument("--scenarios-dir", type=Path, default=PROJECT_ROOT / "outputs/rule_baseline_formal/scenarios")
    parser.add_argument("--phase-library", type=Path, default=PROJECT_ROOT / "data/metadata/junction_82_phase_library.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_replay_v1")
    parser.add_argument(
        "--allow-reservation-phase-prior",
        action="store_true",
        help=(
            "Treat the selected virtual phase as a reservation-planning prior; "
            "the vehicle-level reservation remains the primary control action."
        ),
    )
    args = parser.parse_args()
    manifest = build_roadside_replay(
        scenarios_dir=args.scenarios_dir.resolve(),
        phase_library_path=args.phase_library.resolve(),
        output_dir=args.output_dir.resolve(),
        allow_reservation_phase_prior=args.allow_reservation_phase_prior,
    )
    print(json.dumps({key: manifest[key] for key in ("schema_version", "scenario_count", "transition_count", "train_transition_count", "validation_transition_count", "seed100_access_count")}, indent=2))


if __name__ == "__main__":
    main()
