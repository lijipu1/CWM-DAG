from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.hierarchical_completion_audit import generate_completion_audit


def main() -> None:
    result = generate_completion_audit(
        project_root=ROOT,
        output_dir=ROOT / "outputs/hierarchical_dreamer/completion_audit_20260810",
    )
    print(
        json.dumps(
            {
                "completion": result["completion"],
                "json_path": result["json_path"],
                "report_path": result["report_path"],
                "remaining_blockers": result["remaining_blockers"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
