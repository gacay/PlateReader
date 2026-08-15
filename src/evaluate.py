"""
The scoring script.

Every number the report quotes comes out of here, and every number carries the
condition it was measured under. A number without conditions costs 5 points.

Cutting mistakes and reading mistakes are counted separately. If a 6 character
plate comes back as 5 crops, that is not the model's fault and no amount of
retraining fixes it.

Run:
    python -m src.evaluate
    python -m src.evaluate --model cnn_plate_font --condition clean
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import CLASSES, NUM_CLASSES, PLATE_LAYOUT, PLATES, RESULTS
from .infer import read_plate
from .model import DEFAULT_MODEL, MODEL_NAMES
from .train import git_commit


def load_manifest(condition: str = None):
    """Read the labels file the plate generator wrote."""
    path = PLATES / "labels.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} not found.\nRun: python -m src.generate_plates"
        )
    rows = list(csv.DictReader(open(path)))
    if condition:
        rows = [r for r in rows if r["condition"] == condition]
    return rows


def score(model_name: str = DEFAULT_MODEL, condition: str = None,
          limit: int = None, layout: str = PLATE_LAYOUT):
    """
    Read every plate in the manifest and tally the results.

    Character accuracy is computed only on plates where the cutting step
    produced the right number of crops. Mixing the two would let a cutting bug
    masquerade as a model problem.

    The generated plates all follow PLATE_LAYOUT, so we pass that to the
    reader by default. This is a realistic operating condition: production
    plates in a given jurisdiction have a known layout, and the reader should
    use it. Pass layout="" to score without the constraint (for ablation).
    """
    rows = load_manifest(condition)
    if limit:
        rows = rows[:limit]

    per_condition = defaultdict(lambda: {
        "plates": 0, "cut_ok": 0, "plate_exact": 0,
        "chars_total": 0, "chars_right": 0,
    })
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    reads_for_cost = []

    for row in rows:
        truth = row["text"]
        cond = row["condition"]
        read = read_plate(PLATES / row["file"], model_name, layout=layout or None)

        stats = per_condition[cond]
        stats["plates"] += 1

        cut_ok = len(read.text) == len(truth)
        if cut_ok:
            stats["cut_ok"] += 1
            stats["chars_total"] += len(truth)
            for true_ch, pred_ch in zip(truth, read.text):
                if true_ch == pred_ch:
                    stats["chars_right"] += 1
                confusion[CLASSES.index(true_ch), CLASSES.index(pred_ch)] += 1

        exact = read.text == truth
        if exact:
            stats["plate_exact"] += 1

        reads_for_cost.append({
            "condition": cond,
            "truth": truth,
            "read": read.text,
            "correct": bool(exact),
            "confidence": round(read.plate_confidence, 4),
            "cut_ok": bool(cut_ok),
            "used_fallback": bool(read.used_fallback),
        })

    return per_condition, confusion, reads_for_cost


def summarise(per_condition):
    """Turn the raw tallies into the table the results summary prints."""
    out = []
    for cond, s in sorted(per_condition.items()):
        out.append({
            "condition": cond,
            "plates": s["plates"],
            "cutting_success": round(s["cut_ok"] / max(s["plates"], 1), 4),
            "character_accuracy": round(s["chars_right"] / max(s["chars_total"], 1), 4),
            "plate_accuracy": round(s["plate_exact"] / max(s["plates"], 1), 4),
        })

    totals = {
        "plates": sum(s["plates"] for s in per_condition.values()),
        "cut_ok": sum(s["cut_ok"] for s in per_condition.values()),
        "chars_total": sum(s["chars_total"] for s in per_condition.values()),
        "chars_right": sum(s["chars_right"] for s in per_condition.values()),
        "plate_exact": sum(s["plate_exact"] for s in per_condition.values()),
    }
    out.append({
        "condition": "ALL",
        "plates": totals["plates"],
        "cutting_success": round(totals["cut_ok"] / max(totals["plates"], 1), 4),
        "character_accuracy": round(totals["chars_right"] / max(totals["chars_total"], 1), 4),
        "plate_accuracy": round(totals["plate_exact"] / max(totals["plates"], 1), 4),
    })
    return out


def top_confusions(confusion: np.ndarray, n: int = 12):
    """The character pairs the model mixes up most often."""
    pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and confusion[i, j] > 0:
                pairs.append((CLASSES[i], CLASSES[j], int(confusion[i, j])))
    pairs.sort(key=lambda p: -p[2])
    return pairs[:n]


def save_confusion_chart(confusion: np.ndarray, path: Path):
    """Draw the 36 by 36 confusion matrix. Saved, not shown, so it works headless."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    normalised = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(normalised, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(list(CLASSES), fontsize=7)
    ax.set_yticklabels(list(CLASSES), fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Character confusion, share of each true class")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the reader on the generated plates.")
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument("--condition", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--layout", type=str, default=PLATE_LAYOUT,
                        help='slot pattern for layout-aware decoding. Pass "" to disable.')
    args = parser.parse_args()

    per_condition, confusion, reads = score(args.model, args.condition,
                                            args.limit, args.layout)
    table = summarise(per_condition)

    print(f"\nModel: {args.model}\n")
    header = f"{'condition':>10}  {'plates':>7}  {'cutting':>8}  {'chars':>8}  {'plates OK':>10}"
    print(header)
    print("-" * len(header))
    for row in table:
        print(f"{row['condition']:>10}  {row['plates']:>7}  "
              f"{row['cutting_success'] * 100:>7.1f}%  "
              f"{row['character_accuracy'] * 100:>7.1f}%  "
              f"{row['plate_accuracy'] * 100:>9.1f}%")

    csv_path = RESULTS / f"accuracy_by_condition_{args.model}.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)

    (RESULTS / "reads.json").write_text(json.dumps(reads, indent=2))
    np.save(RESULTS / f"confusion_{args.model}.npy", confusion)
    save_confusion_chart(confusion, RESULTS / f"confusion_{args.model}.png")

    # Stamp the run so every reported number is traceable to a model and a date.
    overall = next((r for r in table if r["condition"] == "ALL"), {})
    (RESULTS / "run_info.json").write_text(json.dumps({
        "model": args.model,
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": git_commit(),
        "condition_filter": args.condition or "all",
        "plates_scored": overall.get("plates"),
        "overall_character_accuracy": overall.get("character_accuracy"),
        "overall_plate_accuracy": overall.get("plate_accuracy"),
        "overall_cutting_success": overall.get("cutting_success"),
    }, indent=2))

    print("\nMost common mix-ups (true -> predicted, count)")
    for true_ch, pred_ch, count in top_confusions(confusion):
        print(f"  {true_ch} -> {pred_ch}: {count}")

    print(f"\nWritten: {csv_path}")
    print(f"Written: {RESULTS / 'reads.json'}")
    print(f"Written: {RESULTS / f'confusion_{args.model}.png'}")
    print("\nNext: python -m src.decide")


if __name__ == "__main__":
    main()
