"""Check the entire working tree, counting both sides of renames."""

import argparse
import json
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def changed_paths(base: str | None) -> set[str]:
    def git(*args: str) -> list[str]:
        data = subprocess.check_output(["git", *args], cwd=ROOT)
        return (
            data.decode("utf-8", errors="surrogateescape").rstrip("\0").split("\0")
            if data
            else []
        )

    if base:
        paths = set(
            git(
                "diff",
                "--no-renames",
                "--name-only",
                "-z",
                "--end-of-options",
                base,
                "--",
            )
        )
        paths.update(git("ls-files", "--others", "--exclude-standard", "-z"))
    else:
        paths = {
            item[3:]
            for item in git(
                "status",
                "--porcelain=v1",
                "-z",
                "--no-renames",
                "--untracked-files=all",
            )
        }
    return {path.replace("\\", "/") for path in paths}


def main() -> int:
    workers = json.loads((HERE / "workstreams.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=workers, required=True)
    parser.add_argument("--base")
    args = parser.parse_args()
    try:
        paths = changed_paths(args.base)
    except (OSError, subprocess.CalledProcessError):
        print("FAIL ownership: cannot inspect Git working tree")
        return 1
    patterns = workers[args.worker]
    outside = sorted(
        path for path in paths if not any(fnmatchcase(path, p) for p in patterns)
    )
    for path in outside:
        print(f"FAIL {args.worker}: {path}")
    if not outside:
        print(f"PASS {args.worker} ({len(paths)} paths)")
    return int(bool(outside))


if __name__ == "__main__":
    raise SystemExit(main())
