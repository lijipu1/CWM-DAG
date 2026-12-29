from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.vehicle.dreamer_adapter.m8c_d6_d7_actor_critic_gate import DEFAULT_D5B_DIR, DEFAULT_D6_DIR  # noqa: E402
from src.agents.vehicle.dreamer_adapter.m8c_d6r_actor_reentry_decomposition_audit import (  # noqa: E402
    DEFAULT_D6R_DIR,
    run_m8c_d6r_actor_reentry_decomposition_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M8C-D6R Actor re-entry decomposition audit.")
    parser.add_argument("--d5b-run-dir", type=Path, default=DEFAULT_D5B_DIR)
    parser.add_argument("--d6-run-dir", type=Path, default=DEFAULT_D6_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_D6R_DIR)
    args = parser.parse_args()
    result = run_m8c_d6r_actor_reentry_decomposition_audit(
        d5b_run_dir=args.d5b_run_dir,
        d6_run_dir=args.d6_run_dir,
        output_dir=args.output_dir,
    )
    print(result)


if __name__ == "__main__":
    main()
