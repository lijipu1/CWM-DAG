#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.value_adapter_design_audit import DEFAULT_OUTPUT, run_value_adapter_design_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit official DreamerV3 value path and Vehicle adapter integration design.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = run_value_adapter_design_audit(output_dir=args.output_dir)
    print(
        "value_adapter_design_audit complete: "
        f"selected={summary['selected_design']} "
        f"ready_for_adapter_implementation={summary['ready_for_adapter_implementation']}"
    )


if __name__ == "__main__":
    main()

