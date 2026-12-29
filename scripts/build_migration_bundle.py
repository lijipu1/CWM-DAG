"""Build the verified v348/v235 migration package without changing runtime files."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache", ".venv", ".venv-control"}
TOP_FILES = [
    ".gitignore", "run_evaluation.py", "run_training.py", "train.py",
    "smoke_inference.py", "compare_reproduction.py", "summarize_results.py",
    "requirements-hierarchical.txt", "pytest.ini",
    "SOURCE_FILES_SHA256.json", "SOURCE_RECOVERY_AUDIT.json",
    "SOURCE_RECOVERY_RESOLUTIONS.json", "TEST_RECOVERY_AUDIT.json",
    "TEST_RECOVERY_LATER_ADDITIONS.txt", "TEST_RECOVERY_RESOLUTIONS.json",
    "PROJECT_STATUS_20261019.md", "COOPERATIVE_OPTIMIZATION_20261019.md",
    "COOPERATIVE_FOLLOWUP_20261019.md", "RESERVATION_MECHANISM_20261019.md",
    "REPORT_5.4.7_实验与交付_20261020.md",
]
TREES = [
    "src", "scripts", "configs", "data", "weights", "third_party",
    "training_assets", "tests", "docs", "environment", "project_reference",
    "evidence/v348_original", "evidence/conversation",
]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def copy(source, target):
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_tree(source, target):
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if path.is_file() and not SKIP_PARTS.intersection(relative.parts) and path.suffix != ".pyc":
            copy(path, target / relative)


def prepare(stage):
    if stage.exists():
        raise FileExistsError(f"Use a new staging directory: {stage}")
    runtime = json.loads((ROOT / "outputs/report547_original/input_manifest.json")
                         .read_text(encoding="utf-8"))
    changed = [name for name, expected in runtime["files"].items()
               if not (ROOT / name).is_file() or sha(ROOT / name) != expected]
    if changed:
        raise RuntimeError(f"Runtime changed since the verified full matrix: {changed}")
    stage.mkdir(parents=True)
    for name in TOP_FILES:
        copy(ROOT / name, stage / name)
    for name in TREES:
        copy_tree(ROOT / name, stage / name)
    for name in ["AGENTS.md", "README_迁移使用说明.md", "VERSION_版本选择与证据.md",
                 "HANDOVER_当前问题与后续工作.md", "VALIDATION_迁移验证.md",
                 "RELEASE.json", "FILE_MANIFEST.json"]:
        copy(ROOT / name, stage / "provenance" / name)
    for path in (ROOT / "scripts/migration_templates").iterdir():
        if path.is_file():
            copy(path, stage / path.name)
    for name in ["source_change_events.jsonl.gz", "recover_historical_source.py",
                 "v694_frozen_source_hashes.json", "version_scene_comparison.csv"]:
        copy(ROOT / "evidence" / name, stage / "evidence" / name)
    fresh = ROOT / "outputs/report547_original"
    for name in ["input_manifest.json", "input_unchanged_check.json",
                 "historical_reproduction_check.json", "paired_matrix_report.json"]:
        copy(fresh / name, stage / "evidence/latest_full_matrix" / name)
    report = ROOT / "outputs/report547_final"
    for name in ["data", "figures", "tables", "reproduce"]:
        copy_tree(report / name, stage / "reports/section_5_4_7" / name)
    for path in report.iterdir():
        if path.is_file() and path.suffix in {".docx", ".md", ".json", ".pdf"} \
                and not path.name.endswith(".full.pdf"):
            copy(path, stage / "reports/section_5_4_7" / path.name)
    copy(report / "原始配对实验数据.zip", stage / "evidence/latest_full_matrix_20261020.zip")
    write_json(stage / "environment/runtime-inputs-20261020.json", {
        "schema": runtime["fingerprint_schema"],
        "source_full_matrix_git_commit": runtime["git_commit"],
        "control_baseline_tag": "control-geometry-baseline-20261019",
        "files": runtime["files"],
    })
    release = json.loads((ROOT / "RELEASE.json").read_text(encoding="utf-8"))
    release.update({
        "release": "traffic_control_v348_v235_20261020",
        "purpose": "portable_verified_default_with_matched_weights_and_evidence",
        "source_git_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "source_git_branch": subprocess.check_output(
            ["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip(),
        "build_script_sha256": sha(Path(__file__)),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_file_count": len(runtime["files"]),
        "scope": "One default v348/v235 pair, full runtime, training replay, tests, "
                 "original 12-pair evidence, latest reproduced data and section 5.4.7; "
                 "excludes failed worktrees, later weights, virtualenv and Git database.",
        "research_current_included": False,
        "validation": {
            "latest_full_matrix_pairs": 12,
            "paired_vehicles": 2796,
            "historical_reproduction_passed": True,
            "runtime_matches_latest_full_matrix": True,
            "portable_extraction_record": "evidence/migration_check/validation.json",
            "training_rerun": False,
        },
    })
    write_json(stage / "RELEASE.json", release)
    (stage / "outputs").mkdir()
    (stage / "outputs/.gitkeep").write_bytes(b"")


def seal(stage, archive):
    if not stage.is_dir():
        raise NotADirectoryError(stage)
    entries = []
    for path in sorted(stage.rglob("*")):
        relative = path.relative_to(stage)
        if not path.is_file() or path.name == "FILE_MANIFEST.json" and len(relative.parts) == 1:
            continue
        if SKIP_PARTS.intersection(relative.parts) or path.suffix == ".pyc":
            continue
        if relative.parts[0] == "outputs" and relative.as_posix() != "outputs/.gitkeep":
            raise RuntimeError("Refusing to package test outputs as runtime files")
        entries.append({"path": relative.as_posix(), "size": path.stat().st_size, "sha256": sha(path)})
    write_json(stage / "FILE_MANIFEST.json", {"schema_version": "migration_file_manifest_v2",
               "self_excluded": "FILE_MANIFEST.json", "files": entries})
    subprocess.run([__import__("sys").executable, "-X", "utf8", str(stage / "verify_bundle.py")],
                   cwd=stage, check=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                         allowZip64=True) as zf:
        for relative in [x["path"] for x in entries] + ["FILE_MANIFEST.json"]:
            zf.write(stage / relative, f"{stage.name}/{relative}")
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure: {bad}")
    digest = sha(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n",
                                                encoding="utf-8", newline="\n")
    print(json.dumps({"archive": str(archive), "size_bytes": archive.stat().st_size,
                      "sha256": digest, "files": len(entries) + 1}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--seal-only", action="store_true")
    args = parser.parse_args()
    stage, archive = args.stage.resolve(), args.zip.resolve()
    if not args.seal_only:
        prepare(stage)
    seal(stage, archive)


if __name__ == "__main__":
    main()
