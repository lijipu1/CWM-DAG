"""Run a complete development subset with before/after input fingerprints."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from run_parallel_historical_matrix import fingerprint, PENETRATIONS, FINGERPRINT_SCHEMA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--penetrations", nargs="+", type=float, choices=PENETRATIONS, required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=(42, 73), required=True)
    a = p.parse_args()
    root = a.project_root.resolve(strict=True)
    output = (root / a.output).resolve()
    if (not output.is_relative_to(root) or output.exists()
            or len(set(a.penetrations)) != len(a.penetrations)
            or len(set(a.seeds)) != len(a.seeds)):
        p.error("Use a new output directory and unique development scenes")
    for weight in ("actor", "world_model"):
        if not (root / "weights" / weight / "checkpoint.pkl").is_file():
            p.error("Missing paired checkpoint: " + weight)
    output.mkdir(parents=True)
    before = fingerprint(root)
    full = set(a.penetrations) == set(PENETRATIONS) and set(a.seeds) == {42, 73}
    manifest = {"files": before, "fingerprint_schema": FINGERPRINT_SCHEMA,
        "python": sys.version, "executable": sys.executable,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "jax", "libsumo")},
        "git_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "penetrations": a.penetrations, "seeds": a.seeds, "full_historical_matrix": full,
        "expected_pair_count": len(a.penetrations)*len(a.seeds)}
    (output / "input_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    command = [sys.executable, str(root / "run_evaluation.py"), "--output", str(output / "result"),
        "--penetrations", *map(str, a.penetrations), "--seeds", *map(str, a.seeds), "--device", "cpu"]
    with (output / "process.log").open("wb") as log:
        result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    after = fingerprint(root)
    report_path = output / "result/paired_matrix_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    complete = (report.get("pair_count_complete", False)
                and report.get("pair_count") == manifest["expected_pair_count"])
    check = {"returncode": result.returncode, "runtime_inputs_unchanged": before == after,
        "changed": sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k)),
        "requested_pairs_complete": complete, "full_historical_matrix": full,
        "formal_acceptance_passed": report.get("aggregate", {}).get("formal_acceptance_passed", False)}
    (output / "input_unchanged_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(json.dumps(check))
    return int(result.returncode != 0 or before != after or not complete)


if __name__ == "__main__":
    raise SystemExit(main())
