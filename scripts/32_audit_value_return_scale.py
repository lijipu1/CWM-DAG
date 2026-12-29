from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.value_return_scale_audit import (
    DEFAULT_FAILED_RUN,
    DEFAULT_OUTPUT,
    run_value_return_scale_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Vehicle Actor-Critic value/return scale and continuation bootstrap.")
    parser.add_argument("--failed-run-dir", type=Path, default=DEFAULT_FAILED_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    summary = run_value_return_scale_audit(failed_run_dir=args.failed_run_dir, output_dir=args.output_dir)
    print(
        "value_return_scale_audit complete: "
        f"classification={summary['critic_instability_classification']['primary_classification']} "
        f"ready_for_online_shadow_test={summary['ready_for_online_shadow_test']}"
    )


if __name__ == "__main__":
    main()
