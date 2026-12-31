"""Compare a combined L4 JSON report to the documented packed64 runs.

Keys: pytest (passed, failed, subtests_passed), verify (CLI report),
packed64.longest and packed64.mean (ms, vram_gib or CLI measurements),
inference (lora_overhead_pct or sample_overhead_pct and serve_overhead_pct).
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

BASELINE = Path(__file__).with_name("baseline_l4.json")


def number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def compare(report: dict, baseline: dict) -> bool:
    passed = True
    print(f"{'Metric':36} {'Actual':>12} {'Limit':>12}  Result")

    def check(name: str, value: Any, limit: float | bool, op: str = "<=") -> None:
        nonlocal passed
        if op == "==":
            ok = value is limit
        else:
            ok = number(value) and (value >= limit if op == ">=" else value <= limit)
            if not name.startswith("inference"):
                ok = ok and value >= 0
        passed &= ok
        actual = (
            f"{value:.7g}"
            if number(value)
            else (str(value) if isinstance(value, bool) else "missing")
        )
        print(
            f"{name:36} {actual:>12} {op + str(limit):>12}  {'PASS' if ok else 'FAIL'}"
        )

    def unwrap(data: dict) -> dict:
        if "state" in data and data["state"] != "ok":
            raise ValueError("failed CLI report")
        return data.get("report", data)

    tests = report.get("pytest", {})
    limits = baseline["pytest"]
    check("pytest.passed", tests.get("passed"), limits["min_passed"], ">=")
    check("pytest.failed", tests.get("failed", 0), limits["max_failed"])
    if "subtests_passed" in tests:
        check(
            "pytest.subtests_passed",
            tests["subtests_passed"],
            limits["min_subtests_passed"],
            ">=",
        )

    verify = unwrap(report.get("verify", {}))
    for key in ("semantic", "codebook"):
        scores = verify.get(key, {})
        heads = scores.get("per_codebook", [])
        for index, row in enumerate([scores, *heads]):
            label = key if not index else f"{key}.q{index}"
            cap = baseline["verify"][key]
            check(f"{label}.l2", row.get("relative_l2", row.get("l2")), cap["max_l2"])
            check(f"{label}.kl", row.get("kl"), cap["max_kl"])
    check(
        "reload_equal",
        verify.get("reload_equal"),
        baseline["verify"]["reload_equal"],
        "==",
    )

    for kind, cap in baseline["packed64"].items():
        run = unwrap(report.get("packed64", {}).get(kind, {}))
        ms, gib = run.get("ms"), run.get("vram_gib")
        if "measurements" in run:
            if (
                run.get("expert_mode") != "packed64"
                or run.get("checkpointing") is not False
                or run.get("compile_model") is not False
                or (kind == "mean" and run.get("length_bucketing") is not True)
            ):
                raise ValueError("wrong benchmark settings")
            repeats = [r for r in run["measurements"] if r["phase"] == "repeat"]
            if not repeats or not all(
                number(r[k]) and r[k] > 0
                for r in repeats
                for k in ("ms", "device_used")
            ):
                raise ValueError("invalid repeat measurements")
            # Match the report's precision after aggregating, not before.
            ms = round(mean(r["ms"] for r in repeats), 1)
            gib = round(max(r["device_used"] for r in repeats) / 2**30, 2)
        for metric, value in (("ms", ms), ("vram_gib", gib)):
            check(
                f"packed64.{kind}.{metric}",
                value if number(value) and value > 0 else None,
                cap[metric],
            )

    inference = report.get("inference", {})
    caps = baseline["inference"]
    if "lora_overhead_pct" in inference:
        check(
            "inference.lora_overhead_pct",
            inference["lora_overhead_pct"],
            caps["max_lora_overhead_pct"],
        )
    if "lora_overhead_pct" not in inference or any(
        k in inference for k in ("sample_overhead_pct", "serve_overhead_pct")
    ):
        for metric in ("sample_overhead_pct", "serve_overhead_pct"):
            check(f"inference.{metric}", inference.get(metric), caps[metric])
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        return int(not compare(report, baseline))
    except (OSError, ValueError, KeyError, AttributeError, TypeError, OverflowError):
        print("FAIL invalid or unreadable L4 report")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
