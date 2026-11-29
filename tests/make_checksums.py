"""Regenerate tests/detector_checksums.json after an intentional change to detector/*.py."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sums = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted((root / "detector").glob("*.py"))}
(Path(__file__).parent / "detector_checksums.json").write_text(json.dumps(sums, indent=2, sort_keys=True))
print("written", len(sums), "checksums")
