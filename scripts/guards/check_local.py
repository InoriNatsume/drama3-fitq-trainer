"""Run the local project gate, excluding archived snapshots and CUDA tests."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> int:
    python = sys.executable
    ruff = ["ruff"] if shutil.which("ruff") else ["uvx", "ruff"]
    paths = [p for p in ("src", "scripts", "tests") if (ROOT / p).is_dir()]
    checks = {
        "ruff check": [*ruff, "check", *paths],
        "ruff format": [*ruff, "format", "--check", *paths],
        "frozen": [python, str(HERE / "check_frozen.py")],
        "boundaries": [python, str(HERE / "check_boundaries.py")],
        "pytest": [python, "-m", "pytest", "-q", "-m", "not cuda", "tests"],
    }
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    results: dict[str, str] = {}
    for name, cmd in checks.items():
        print(f"\n--- {name} ---", flush=True)
        if name == "pytest" and not (ROOT / "tests").is_dir():
            results[name] = "SKIP (no tests directory)"
            continue
        try:
            code = subprocess.run(cmd, check=False, cwd=ROOT, env=env).returncode
        except OSError as exc:
            print(f"Cannot start {cmd[0]}: {exc}")
            code = 1
        if name == "pytest" and code == 5:
            results[name] = "SKIP (0 non-CUDA tests selected)"
        else:
            results[name] = "PASS" if code == 0 else f"FAIL (exit {code})"

    print("\nCheck           Result")
    for name, result in results.items():
        print(f"{name:15} {result}")
    return int(any(s.startswith("FAIL") for s in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
