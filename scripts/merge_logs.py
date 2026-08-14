"""
Merge training-history logs from several machines into one comparison table.

Every training run appends one line to results/train_history.jsonl (see
src/train.py). Because that file is append-only, merging the logs from two
machines is just concatenation plus de-duplication.

Workflow across machines:
    1. Train on machine A (say your Mac). It writes results/train_history.jsonl.
    2. Copy that file off, e.g. rename it train_history_mac.jsonl.
    3. Train on machine B (your Windows laptop). It writes its own
       train_history.jsonl.
    4. Put both files in results/ on one machine and run this script.

Run:
    python scripts/merge_logs.py                     # merge every *.jsonl in results/
    python scripts/merge_logs.py a.jsonl b.jsonl     # merge specific files

Writes results/train_history_merged.jsonl and
results/model_comparison_all_machines.csv, one row per run, so you can compare
the same model across machines side by side.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(paths) -> list:
    """Read every JSONL line from the given files, dropping exact duplicates."""
    seen, rows = set(), []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            key = json.dumps(record, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            rows.append(record)
    return rows


def main() -> None:
    args = sys.argv[1:]
    if args:
        paths = [Path(a) for a in args]
    else:
        paths = sorted(RESULTS.glob("*.jsonl"))
    paths = [p for p in paths if p.name != "train_history_merged.jsonl"]

    if not paths:
        raise SystemExit(
            "No .jsonl logs found. Train something first, or pass file paths.\n"
            "Each run appends to results/train_history.jsonl."
        )

    rows = load(paths)
    rows.sort(key=lambda r: (r.get("trained_at", ""), r.get("model", "")))

    merged = RESULTS / "train_history_merged.jsonl"
    merged.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    fieldnames = []
    for r in rows:
        for key in r:
            if key not in fieldnames:
                fieldnames.append(key)

    csv_path = RESULTS / "model_comparison_all_machines.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Merged {len(rows)} runs from {len(paths)} file(s):\n")
    print(f"  {'trained_at':17} {'model':5} {'test':6} {'secs':>6}  device / machine")
    print("  " + "-" * 68)
    for r in rows:
        print(f"  {r.get('trained_at', '?'):17} {r.get('model', '?'):5} "
              f"{str(r.get('test_accuracy', '?')):6} {str(r.get('training_seconds', '?')):>6}  "
              f"{r.get('device', '?')} · {r.get('os', '?')} ({r.get('hostname', '?')})")
    print(f"\nWritten: {merged}")
    print(f"Written: {csv_path}")


if __name__ == "__main__":
    main()
