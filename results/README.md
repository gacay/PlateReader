# Results

Every file here is written by a script, never by hand, and every number states
the conditions it was measured under. If a number is not in one of these files,
it does not go in the report.

## Important: the committed files are a placeholder run

The results currently in this folder came from a **fonts-only** training run
(the model trained on rendered printed characters, no EMNIST). That run exists
only to prove the pipeline works end to end before the real data is in place.
**They are not the numbers for the report.**

To produce the real numbers, run the pipeline on real EMNIST (see below), which
overwrites these files.

## Regenerate on real EMNIST

With the EMNIST ByClass files already in `data/raw/`:

```
# macOS / Linux
python3 scripts/setup_all.py --skip-download --target 4000

# Windows
python scripts/setup_all.py --skip-download --target 4000
```

`--target 4000` caps each of the 36 classes to 4,000 samples when balancing, so
training stays to a few minutes instead of tens of minutes. Drop it to use the
full median-balanced set. That one command regenerates the plates, builds the
dataset, trains, scores, and picks the trust cutoff.

## What each file holds

| File | Written by | Holds |
|---|---|---|
| `accuracy_by_condition_<model>.csv` | `evaluate.py` | character, plate, and cutting accuracy per condition |
| `reads.json` | `evaluate.py` | every read with its truth, confidence, and correct flag |
| `run_info.json` | `evaluate.py` | model, date, git commit, and headline accuracy of the scoring run |
| `confusion_<model>.png` / `.npy` | `evaluate.py` | the 36×36 confusion matrix |
| `train_log_<model>.csv` | `train.py` | per-epoch loss, accuracy, and seconds |
| `model_comparison.csv` / `.json` | `train.py` | every model side by side, with device, date, commit, and machine specs |
| `train_history.jsonl` | `train.py` | append-only log, one line per training run, mergeable across machines |
| `model_comparison_all_machines.csv` | `merge_logs.py` | every run from every machine after merging the history logs |
| `cost_by_cutoff.csv` | `decide.py` | yearly cost at every trust cutoff |
| `cost_by_cutoff.png` | `decide.py` | the cost curve with the lowest point marked |
| `recommended_cutoff.json` | `decide.py` | the cutoff with the lowest yearly cost |
| `captures/` | `webcam.py` | frames and crops saved with the `s` key (not committed) |

## Reproducibility

`model_comparison.json` now records the **device**, the **date**, and the **git
commit** for each run, and `run_info.json` does the same for scoring. So a
118.8s training time or a 99% accuracy can be traced to a specific machine and a
specific version of the code, which is what makes the result reproducible rather
than a screenshot.
