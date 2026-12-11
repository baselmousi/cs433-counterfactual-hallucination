"""How far every white-box run is, and what went wrong. Any python3, nothing to install:

    python3 scripts/whitebox_status.py [name filter, e.g. compare]
"""

import csv
import json
import sys
from pathlib import Path


def main(root=Path("results/whitebox")):
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    runs = sorted(d for d in root.glob("*") if (d / "examples").is_dir() and wanted in d.name)
    if not runs:
        print("no run matching", repr(wanted), "in", root)
        return
    print(f"{'run':34} {'done':11} {'errors':7} {'warnings':9} state")
    problems = []
    for d in runs:
        total = None
        if (d / "selection.csv").exists():
            with (d / "selection.csv").open(encoding="utf-8", newline="") as f:
                total = sum(r.get("selected") == "True" for r in csv.DictReader(f))
        ok = errors = odd = 0
        for p in (d / "examples").glob("*/summary.json"):
            try:
                info = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:  # being written right now
                continue
            if info.get("status") == "error":
                errors += 1
                problems.append((d.name, info.get("error", "")))
            else:
                ok += 1
                odd += any(x in str(info.get("flags")) for x in ("mismatch", "generate"))
        failed = ""
        if (d / "runs.jsonl").exists():
            for line in (d / "runs.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                failed = r["status"]
                probe = r.get("localisation_probe")
                if probe and not probe.get("passed"):
                    problems.append((d.name, "position check failed (see whitebox.log)"))
        state = ("finished" if total and ok >= total else "has errors" if errors else
                 "stopped early" if failed == "failed" else "partly done")
        done = f"{ok}/{total or '?'}"
        print(f"{d.name:34} {done:11} {errors:<7} {odd:<9} {state}")
    seen = set()
    for name, message in problems:
        if (name, message) not in seen:
            seen.add((name, message))
            print("  !", name + ":", message[:160])


if __name__ == "__main__":
    main()
