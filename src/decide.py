"""
Stage 8: decide whether to bill a read or send it to a person.

This is a business rule, not a model. The COO does not need our accuracy
number. She needs to know which reads we trust and what the policy costs.

Raise the cutoff and fewer wrong bills go out, but more reads land on someone's
desk. Lower it and the reverse happens. Somewhere in the middle the yearly cost
is lowest. sweep_cutoffs finds it.

Run:
    python -m src.decide --results results/reads.json
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from .config import (
    COST_HUMAN_REVIEW, COST_WRONG_BILL, READS_PER_YEAR, RESULTS, TRUST_CUTOFF,
)


@dataclass
class Decision:
    """What we chose to do with one read, and why."""
    text: str
    confidence: float
    action: str      # "bill" or "review"
    reason: str


def decide(text: str, plate_confidence: float,
           cutoff: float = TRUST_CUTOFF,
           used_fallback: bool = False,
           expected_length: int = None) -> Decision:
    """
    Apply the rule to one read.

    Three things send a read to a person: low confidence, a character count that
    does not match what we expect, and a read that only worked because the
    equal-column fallback ran.
    """
    if expected_length is not None and len(text) != expected_length:
        return Decision(text, plate_confidence, "review",
                        f"found {len(text)} characters, expected {expected_length}")
    if used_fallback:
        return Decision(text, plate_confidence, "review",
                        "the cutting step fell back to equal columns")
    if plate_confidence < cutoff:
        return Decision(text, plate_confidence, "review",
                        f"confidence {plate_confidence:.2f} is below the {cutoff:.2f} cutoff")
    return Decision(text, plate_confidence, "bill",
                    f"confidence {plate_confidence:.2f} is at or above the {cutoff:.2f} cutoff")


def yearly_cost(reads: Sequence[dict], cutoff: float,
                reads_per_year: int = READS_PER_YEAR) -> dict:
    """
    What this cutoff would cost Meridian in a year.

    `reads` is a list of dicts with keys `correct` (bool) and `confidence`
    (float), measured on our test set. We scale the shares up to the real yearly
    volume rather than pretending our test set is the whole business.
    """
    if not reads:
        return {}

    n = len(reads)
    auto = [r for r in reads if r["confidence"] >= cutoff]
    review = [r for r in reads if r["confidence"] < cutoff]
    auto_wrong = [r for r in auto if not r["correct"]]

    share_auto = len(auto) / n
    share_review = len(review) / n
    share_auto_wrong = len(auto_wrong) / n

    wrong_bills = share_auto_wrong * reads_per_year
    reviewed = share_review * reads_per_year

    cost_bills = wrong_bills * COST_WRONG_BILL
    cost_review = reviewed * COST_HUMAN_REVIEW

    return {
        "cutoff": round(cutoff, 3),
        "share_auto_billed": round(share_auto, 4),
        "share_reviewed": round(share_review, 4),
        "wrong_bills_per_year": int(round(wrong_bills)),
        "reviews_per_year": int(round(reviewed)),
        "cost_wrong_bills": round(cost_bills, 2),
        "cost_reviews": round(cost_review, 2),
        "total_cost": round(cost_bills + cost_review, 2),
    }


def sweep_cutoffs(reads: Sequence[dict], low: float = 0.50,
                  high: float = 0.99, step: float = 0.01) -> List[dict]:
    """Work out the cost at every cutoff between low and high."""
    rows = []
    cutoff = low
    while cutoff <= high + 1e-9:
        row = yearly_cost(reads, cutoff)
        if row:
            rows.append(row)
        cutoff += step
    return rows


def best_cutoff(rows: Sequence[dict]) -> dict:
    """The cutoff with the lowest total yearly cost."""
    return min(rows, key=lambda r: r["total_cost"]) if rows else {}


def save_cost_curve_chart(rows: Sequence[dict], best: dict, path: Path) -> None:
    """
    Plot yearly cost against the trust cutoff and mark the lowest point.

    This is the picture the COO actually reads: raise the cutoff and wrong-bill
    cost falls while review cost climbs, and the total bottoms out somewhere in
    between. Saved headless (Agg) so it works on any machine.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    cutoffs = [r["cutoff"] for r in rows]
    total = [r["total_cost"] for r in rows]
    bills = [r["cost_wrong_bills"] for r in rows]
    reviews = [r["cost_reviews"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(cutoffs, total, color="#185FA5", linewidth=2.5, label="Total yearly cost")
    ax.plot(cutoffs, bills, color="#C0392B", linewidth=1.5, linestyle="--",
            label="Wrong-bill cost")
    ax.plot(cutoffs, reviews, color="#1D9E75", linewidth=1.5, linestyle=":",
            label="Human-review cost")

    if best:
        ax.axvline(best["cutoff"], color="#888780", linewidth=1, alpha=0.7)
        ax.scatter([best["cutoff"]], [best["total_cost"]], color="#185FA5", zorder=5, s=60)
        ax.annotate(
            f"  lowest: {best['cutoff']:.2f}\n  ${best['total_cost']:,.0f}/yr",
            (best["cutoff"], best["total_cost"]),
            textcoords="offset points", xytext=(8, 10), fontsize=10,
        )

    ax.set_xlabel("Trust cutoff (bill automatically at or above this confidence)")
    ax.set_ylabel("Cost per year ($)")
    ax.set_title("Yearly operating cost by trust cutoff")
    ax.get_yaxis().set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(reads: Sequence[dict], out_dir: Path = RESULTS) -> dict:
    """Write the sweep to CSV and print the recommendation."""
    rows = sweep_cutoffs(reads)
    if not rows:
        raise SystemExit("No reads to score. Run evaluate.py first.")

    csv_path = out_dir / "cost_by_cutoff.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best = best_cutoff(rows)
    (out_dir / "recommended_cutoff.json").write_text(json.dumps(best, indent=2))

    chart_path = out_dir / "cost_by_cutoff.png"
    save_cost_curve_chart(rows, best, chart_path)

    print(f"Reads scored: {len(reads)}")
    print(f"Cost table:   {csv_path}")
    print(f"Cost chart:   {chart_path}\n")
    print("Recommended cutoff")
    print(f"  Cutoff:                 {best['cutoff']:.2f}")
    print(f"  Billed automatically:   {best['share_auto_billed'] * 100:.1f}%")
    print(f"  Sent to a person:       {best['share_reviewed'] * 100:.1f}%")
    print(f"  Wrong bills per year:   {best['wrong_bills_per_year']:,}")
    print(f"  Cost of wrong bills:    ${best['cost_wrong_bills']:,.0f}")
    print(f"  Cost of reviews:        ${best['cost_reviews']:,.0f}")
    print(f"  Total per year:         ${best['total_cost']:,.0f}")
    print("\nThe review cost of $%.2f per read is our own assumption, not a client figure."
          % COST_HUMAN_REVIEW)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick the trust cutoff from measured reads.")
    parser.add_argument("--results", type=str, default=str(RESULTS / "reads.json"),
                        help="JSON list of reads with 'correct' and 'confidence'")
    args = parser.parse_args()

    path = Path(args.results)
    if not path.exists():
        raise SystemExit(f"{path} not found.\nRun: python -m src.evaluate")
    reads = json.loads(path.read_text())
    report(reads)


if __name__ == "__main__":
    main()
