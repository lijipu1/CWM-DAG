from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration"


def test_official_dreamerv3_commit_recorded() -> None:
    audit = _json("dreamerv3_source_audit.json")
    assert audit["source"] == "danijar/dreamerv3"
    assert len(audit["commit_hash"]) == 40
    assert audit["repository_url"].endswith("dreamerv3.git")


def test_official_license_preserved() -> None:
    audit = _json("dreamerv3_source_audit.json")
    assert audit["license"]["preserved"] is True
    assert audit["license"]["detected"] == "MIT License"
    assert (PROJECT_ROOT / audit["license"]["path"]).exists()


def test_all_required_dreamer_components_present() -> None:
    audit = _json("dreamerv3_source_audit.json")
    assert audit["component_count"] == 15
    assert audit["present_component_count"] == 15
    assert audit["all_required_components_present"] is True
    assert all(component["present"] for component in audit["components"].values())


def _json(name: str) -> dict:
    path = INTEGRATION_DIR / name
    assert path.exists(), f"Missing integration audit: {path}"
    return json.loads(path.read_text(encoding="utf-8"))
