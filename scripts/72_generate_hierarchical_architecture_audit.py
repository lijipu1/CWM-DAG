from __future__ import annotations

import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.hierarchical_architecture_audit import generate_hierarchical_architecture_audit
from train import run_architecture_status


def main() -> None:
    status_dir = PROJECT_ROOT / "outputs/hierarchical_dreamer/status"
    status = run_architecture_status(
        PROJECT_ROOT / "configs/hierarchical_dreamer.yaml", status_dir
    )
    result = generate_hierarchical_architecture_audit(
        project_root=PROJECT_ROOT,
        status=status,
        output_dir=PROJECT_ROOT / "outputs/hierarchical_dreamer/implementation_audit",
    )
    print(
        json.dumps(
            {
                "report_path": result["report_path"],
                "ready_for_sumo_shadow": result["gates"]["ready_for_sumo_shadow"],
                "ready_for_sumo_online": result["gates"]["ready_for_sumo_online"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
