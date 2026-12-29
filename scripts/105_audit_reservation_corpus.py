#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.reservation_corpus_audit import audit_reservation_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the formal reservation corpus.")
    parser.add_argument("--corpus-root", type=Path, required=True)
    args = parser.parse_args()
    result = audit_reservation_corpus(args.corpus_root)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
