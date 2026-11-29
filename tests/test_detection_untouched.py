"""Guards that the detection code was not changed by the UI redesign.

tests/detector_checksums.json holds SHA-256 hashes of detector/*.py (line endings normalised) taken when the
redesign started. If you change a detector file ON PURPOSE, regenerate the file:

    python tests/make_checksums.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_detector_files_match_recorded_checksums():
    recorded = json.loads((Path(__file__).parent / "detector_checksums.json").read_text())
    actual = {p.name: digest(p) for p in sorted((ROOT / "detector").glob("*.py"))}
    assert set(actual) == set(recorded), f"detector files added or removed: {set(actual) ^ set(recorded)}"
    changed = [name for name in recorded if recorded[name] != actual[name]]
    assert not changed, f"detector files changed since the redesign started: {changed}"


def test_ui_only_reaches_detectors_through_engine():
    """Only ui/engine.py (and read-only config views) may import detector modules."""
    allowed = {"engine.py", "config_view.py", "dashboard.py", "technology.py"}
    offenders = []
    for path in (ROOT / "ui").rglob("*.py"):
        text = path.read_text()
        if ("from detector" in text or "import detector" in text) and path.name not in allowed:
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders


def test_ui_does_not_hardcode_thresholds():
    """Thresholds must come from detector results or detector.config, never from literals in the UI."""
    import re

    pattern = re.compile(r"threshold\s*=\s*0?\.\d+|>=\s*0?\.(31|5)\b")
    offenders = [str(p.relative_to(ROOT)) for p in (ROOT / "ui").rglob("*.py") if pattern.search(p.read_text())]
    assert not offenders, offenders
