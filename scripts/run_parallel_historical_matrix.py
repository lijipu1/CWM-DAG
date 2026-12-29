"""Run all 12 historical pairs in isolated processes; use original acceptance.

Each worker owns one penetration directory. Merge only complete worker reports,
then call the original evaluator's report writer. No resume or short windows.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys


PENETRATIONS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
FINGERPRINT_SCHEMA = "runtime_inputs_v2_all_configs"


def fingerprint(root):
    files = [root / "run_evaluation.py",
             root / "scripts/163_run_v39_fixed_penetration_paired_matrix.py"]
    for folder in ("src", "weights", "data", "third_party", "configs"):
        files.extend(p for p in (root / folder).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    result = {}
    for path in sorted(files):
        with path.open("rb") as stream:
            result[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    root = args.project_root.resolve(strict=True)
    output = (root / args.output).resolve()
    if not output.is_relative_to(root) or output.exists():
        parser.error("Output must be a new directory within the selected project")
    output.mkdir(parents=True)
    before = fingerprint(root)
    (output / "input_manifest.json").write_text(json.dumps({
        "fingerprint_schema": FINGERPRINT_SCHEMA,
        "python": sys.executable, "python_version": sys.version,
        "git_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "files": before, "seeds": [42, 73], "penetrations": PENETRATIONS,
        "workers": args.workers,
    }, indent=2) + "\n", encoding="utf-8")

    # Resolve existing directories before concurrent child processes start.
    # Windows Path.resolve on missing ancestors can race directory creation.
    for penetration in PENETRATIONS:
        (output / "shards" / f"p{round(100 * penetration):03d}").mkdir(parents=True)

    def run(penetration):
        name = f"p{round(100 * penetration):03d}"
        shard = output / "shards" / name
        command = [sys.executable, str(root / "run_evaluation.py"), "--device", "cpu",
                   "--penetrations", str(penetration), "--seeds", "42", "73", "--output", str(shard)]
        with (output / f"{name}.log").open("wb") as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = json.loads((shard / "paired_matrix_report.json").read_text(encoding="utf-8"))
        if not report["pair_count_complete"] or report["pair_count"] != 2:
            raise RuntimeError(f"Incomplete worker: {name}")
        print(f"Completed {name}: 2/2", flush=True)
        return penetration, shard, report

    results, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run, p): p for p in PENETRATIONS}
        for future in as_completed(jobs):
            try:
                results.append(future.result())
            except Exception as error:
                errors.append({"penetration": jobs[future], "error": str(error)})
    after = fingerprint(root)
    (output / "input_unchanged_check.json").write_text(json.dumps({
        "passed": before == after, "errors": errors,
        "changed_files": sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k)),
    }, indent=2) + "\n", encoding="utf-8")
    if errors or before != after:
        raise RuntimeError("Workers failed or experiment inputs changed; refusing complete-matrix aggregation")

    comparisons = []
    for penetration, shard, report in sorted(results):
        name = f"penetration_{round(100 * penetration):03d}"
        shutil.copytree(shard / name, output / name)
        comparisons.extend(report["comparisons"])
    spec = importlib.util.spec_from_file_location("matrix_report_writer",
        root / "scripts/163_run_v39_fixed_penetration_paired_matrix.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator._write_report(output, comparisons, expected_pair_count=12,
        curriculum=evaluator._load_curriculum(root / "configs/historical_v348.yaml"),
        world_model=root / "weights/world_model", actor=root / "weights/actor")
    print("Complete 12/12; inspect formal_acceptance_passed independently.", flush=True)


if __name__ == "__main__":
    main()
