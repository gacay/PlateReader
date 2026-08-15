# Docs: the Meridian plate reader, explained

Onboarding notes for team HJHJ. One file per part of the pipeline, written so
any of us can pick up any stage without reading all the code first.

If you only read one thing, read [00_getting_started.md](00_getting_started.md).
It covers setup and, most importantly, how to get the EMNIST data, which is the
first thing that trips people up.

**Commands are shown for both platforms.** macOS and Linux use `python3` and
`pip3`; Windows uses `python` and `pip`. Run the line that matches your machine.

## The pipeline in one line

A cropped plate picture goes in. Plate text plus a "bill it or send it to a
person" decision comes out. It happens in 8 stages, and each stage takes one
thing and hands the next stage a different thing.

| # | Stage | Code | Explainer |
|---|---|---|---|
| — | Setup and data | `emnist_loader.py`, `scripts/setup_all.py` | [00_getting_started.md](00_getting_started.md) |
| 1 | Make plate images | `generate_plates.py` | [01_generate_plates.md](01_generate_plates.md) |
| 2 | Build character data | `emnist_loader.py`, `fonts_dataset.py` | [02_character_data.md](02_character_data.md) |
| 3+4 | Threshold and cut | `segment.py` | [03_threshold_and_cut.md](03_threshold_and_cut.md) |
| 5 | Size and center | `normalize.py` | [04_normalize.md](04_normalize.md) |
| 6 | Classify and train | `model.py`, `train.py` | [05_classify_and_train.md](05_classify_and_train.md) |
| 7 | Join and score | `infer.py` | [06_infer_join.md](06_infer_join.md) |
| 8 | Decide | `decide.py` | [07_decide.md](07_decide.md) |
| — | Measure | `evaluate.py` | [08_evaluate.md](08_evaluate.md) |
| — | Live demo | `webcam.py`, `app.py` | [09_webcam_and_app.md](09_webcam_and_app.md) |
| — | Settings | `config.py` | [10_config.md](10_config.md) |
| — | The guards | `tests/` | [11_tests.md](11_tests.md) |

## Results, report, and presentation

Written to help build understanding and the final deliverables. Re-run
`python -m src.evaluate` and `python -m src.decide` after training so the drafts
quote your own run's numbers.

These live in [presentationInfo/](presentationInfo/).

| Doc | What it's for |
|---|---|
| [12_reading_the_results.md](presentationInfo/12_reading_the_results.md) | How to read every output file and metric, with the findings already visible |
| [13_results_summary_DRAFT.md](presentationInfo/13_results_summary_DRAFT.md) | Draft of the 2-page results summary (PR-22) |
| [14_business_note_DRAFT.md](presentationInfo/14_business_note_DRAFT.md) | Draft of the 1-page business note for the COO (PR-21) |
| [15_presentation_outline.md](presentationInfo/15_presentation_outline.md) | Slide-by-slide deck content and speaker notes for the 10-minute demo |
| [16_real_world_findings.md](presentationInfo/16_real_world_findings.md) | Why the reader struggles on real plates (logos, gradients, state fonts), with captured evidence |
| [17_engineering_findings.md](presentationInfo/17_engineering_findings.md) | Lessons from tuning the live tool: box geometry, resolution, measured thresholds, the three models, and how industry ALPR compares |
| [pipeline_diagram.svg](presentationInfo/pipeline_diagram.svg) | The 8-stage diagram for the doc and slides |

## Helper scripts

In `scripts/`. Usage and examples are in
[00_getting_started.md](00_getting_started.md).

| Script | What it does |
|---|---|
| `setup_all.py` | Build the data, train both models, score, and pick the cutoff, in one command |
| `merge_logs.py` | Merge `train_history.jsonl` from several machines into one comparison table |
| `make_portable_zip.py` | Zip the code and docs (no data) into a portable archive |

## How each explainer is laid out

Every file follows the same shape so you know where to look:

- **What it does** in plain language
- **Why it matters** to the business case or to the rest of the pipeline
- **How to run it** with real commands
- **The key functions** and what each one is for
- **Gotchas** we already hit or expect to hit
- **Demo questions it answers** from Appendix B of the kickoff document

## The three ideas that hold the whole thing together

1. **One sizing function, shared.** Training images and live camera crops both
   go through `normalize.py`. If they ever drift apart, the model scores well in
   validation and fails on real pictures. This is the single most important
   rule in the repo. See [04_normalize.md](04_normalize.md).

2. **A cutting mistake is not a reading mistake.** If a 6-character plate comes
   back as 5 crops, retraining the model will never fix it. We count the two
   kinds of error separately from day one. See
   [03_threshold_and_cut.md](03_threshold_and_cut.md) and
   [08_evaluate.md](08_evaluate.md).

3. **Every number states its condition.** Accuracy on clean plates and accuracy
   on dim plates are different numbers, and we never report one without saying
   which. See [08_evaluate.md](08_evaluate.md).

## We use EMNIST, not MNIST

A common mix-up worth clearing up now. MNIST is digits only, 0 to 9. Plates have
letters too, so we use **EMNIST** (Extended MNIST), which adds A to Z. There is
no plain-MNIST download anywhere in this project. Full detail in
[00_getting_started.md](00_getting_started.md) and
[02_character_data.md](02_character_data.md).
