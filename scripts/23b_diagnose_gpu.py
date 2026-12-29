from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.vehicle_dreamer_integration import write_environment_boundary, write_gpu_diagnostic


def main() -> None:
    write_environment_boundary()
    audit = write_gpu_diagnostic()
    print(f"gpu_classification={audit['classification']}")
    print(f"jax_backend={audit['jax'].get('backend')}")
    print(f"jax_devices={audit['jax'].get('devices')}")


if __name__ == "__main__":
    main()
