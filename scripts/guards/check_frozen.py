"""Verify every copy of each byte-locked file, including mid-move copies."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> int:
    entries = json.loads((HERE / "frozen.json").read_text(encoding="utf-8"))
    errors = []
    for entry in entries:
        paths = (
            [entry["path"]]
            if "path" in entry
            else [entry["legacy_path"], entry["target_path"]]
        )
        found = False
        for name in paths:
            path = ROOT / name
            try:
                with path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest().upper()
            except FileNotFoundError:
                continue
            except OSError:
                errors.append(f"unreadable: {name}")
                continue
            found = True
            if actual != entry["sha256"]:
                errors.append(f"SHA-256 mismatch: {name} ({actual})")
        if not found:
            errors.append(f"missing: {' or '.join(paths)}")
    for error in errors:
        print("FAIL", error)
    if not errors:
        print(f"PASS frozen ({len(entries)} entries)")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
