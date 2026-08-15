# 05 · Stage 6: classify and train

**Code:** `src/model.py` (the networks) and `src/train.py` (the training loop) ·
**Owner:** Haro

## What it does

Defines two neural networks that turn a 28×28 character image into a predicted
character plus a confidence, and trains them on the `chars_emnist.npz` dataset from
stage 2. Training writes the best weights to `models/`, a per-epoch log to
`results/`, and a row in the model comparison table.

## The two models (`model.py`)

Pick with `--model`.

### `PlateMLP` — the fast baseline

`784 → 128 → 64 → 36`, fully connected, ReLU between layers, `log_softmax` out.

It's the network the team already had working on MNIST, with the last layer
widened from 10 outputs to 36. It exists so we get a real accuracy number on day
2 instead of day 6. Because every pixel connects to every neuron, it has no idea
which pixels sit next to each other, which is the main weakness the CNN fixes.

### `PlateCNN` — the one we expect to ship

Two convolution layers (32 then 64 filters, 3×3, padding 1), 2×2 max pooling,
dropout, then two fully connected layers ending at 36, `log_softmax` out.

- **conv1** learns edges and strokes.
- **conv2** combines them into parts of characters, like the closed loop in an
  `8`.
- **pooling** halves the image to 14×14, cutting the work and making the network
  less fussy about a character sitting a pixel to the left.
- **dropout** (0.25 after pooling, 0.5 before the last layer) turns off a share
  of neurons during training so the network can't lean on any single one. It's
  switched off automatically at evaluation time by `model.eval()`.

Both networks end in `log_softmax` and pair with `NLLLoss`. Helpers:
`build_model(name)` creates one by name, `count_parameters(model)` reports how
many numbers it learns (a demo question), and `get_device()` picks CUDA, then
Apple MPS, then CPU. Everything here runs fine on a CPU.

## Training (`train.py`)

```
# macOS / Linux
python3 -m src.train --model cnn_plate_font
python3 -m src.train --model mlp_emnist --epochs 5

# Windows
python -m src.train --model cnn_plate_font
python -m src.train --model mlp_emnist --epochs 5
```

Flags: `--epochs`, `--batch-size`, `--lr`, `--seed`. Defaults come from
`config.py` (8 epochs, batch 64, learning rate 0.001, seed 42).

What the loop does:

1. **`set_seeds`** fixes Python, NumPy, and Torch randomness. Without it, two
   runs give different numbers and you can't tell whether a change helped or the
   dice rolled better.
2. **`to_tensor`** scales the byte images to floats with the same `PIXEL_MEAN`
   and `PIXEL_STD` that `normalize.py` uses, so training and inference can't
   drift.
3. For each epoch: train, then evaluate on the validation set, then write a CSV
   row (`train_log_<model>.csv`).
4. **Keep the best weights, not the last ones.** The last epoch is often
   slightly overfit compared to the best validation score, so only the best is
   saved to `models/<model>.pt`.
5. After training, reload the best weights and report held-out **test**
   accuracy, then append a row to `model_comparison.json` / `.csv`.

The comparison table (`update_comparison`) keeps one row per model, sorted by
test accuracy. The product lead reads this file, not the terminal.

## Timing and performance (what's recorded)

If training feels slow, that's expected for the CNN, and it's measured. Two
places record timing, both written automatically:

- **Per-epoch:** `results/train_log_<model>.csv` has a `seconds` column, one row
  per epoch, alongside the loss and accuracy curves.
- **Total:** `results/model_comparison.csv` / `.json` has a `training_seconds`
  field for the whole run, next to the parameter count and accuracy.

### What the recorded runs show

From the current `results/` (6 epochs each, seed 42, same data split):

| Model | Parameters | Total time | Per epoch | Test accuracy |
|---|---|---|---|---|
| CNN | 1,629,220 | 118.8s | ~20s | 99.91% |
| MLP | 111,076 | 2.0s | ~0.3s | 98.70% |

So the CNN trains roughly **60x slower** than the MLP for about **+1.2 points**
of test accuracy. That gap is the "takes a while" you noticed, and it's the
price of convolution: the CNN does far more arithmetic per image, and on a CPU
that shows up directly as wall-clock time.

### Why it's slow, and the levers to speed it up

- **Device.** `get_device()` in `model.py` picks a GPU (CUDA), then Apple
  silicon (MPS), then CPU. On a plain CPU the CNN is at its slowest. The device
  is printed at the start of a run (`Device: ...`), so check that line first.
- **Epochs.** The MLP's validation accuracy is basically flat after epoch 2, and
  the CNN after a few epochs too, so `--epochs` is the biggest safe lever. For a
  quick iteration, `--epochs 3` roughly halves the time.
- **Model.** Use `--model mlp_emnist` while you're testing plumbing (2 seconds), and
  only train the CNN when you need the real number. This is exactly why the MLP
  baseline exists.
- **Batch size.** `--batch-size` trades memory for speed; larger batches finish
  an epoch faster if the machine has the RAM.

### One thing to fix

`results/train_log_cnn.csv` is currently **empty**, even though the CNN's total
time is recorded in the comparison table. That means the per-epoch CNN curve was
lost (most likely a run that was interrupted, since the log is opened in write
mode at the start and truncates immediately). Re-run `train --model cnn_plate_font` once
end to end and the per-epoch log will be repopulated, which you'll want for the
training-curve chart in the results write-up (PR-10).

Each run now records the **device**, the **date**, the **git commit**, and the
**machine** (OS, CPU, core count, Python and Torch versions) in
`model_comparison.json`, so a 118.8s time is tied to the exact hardware and code
that produced it. That is what makes a reported number reproducible rather than a
screenshot.

Every run also appends one line to `results/train_history.jsonl`. That file is
append-only, so to compare the same model across machines you copy each
machine's log into one `results/` folder and run `python scripts/merge_logs.py`,
which writes `model_comparison_all_machines.csv` with one row per run. See
[00_getting_started.md](00_getting_started.md).

### Four models, trained together

`python scripts/setup_all.py` trains all four. They pair the two architectures
with the two training sets, so the name is always `{architecture}_{data}`:

- **`mlp_emnist`**, **`cnn_emnist`** — the MLP and the CNN trained on EMNIST
  handwriting only (`chars_emnist.npz`).
- **`mlp_plate_font`**, **`cnn_plate_font`** — the same two networks trained on
  characters set in the real licence-plate font (`chars_plate_font.npz`).

The training data, not the network shape, is what separates the two columns:
`DATASET_FOR_MODEL` in `model.py` maps each name to its dataset and `train.py`
loads whichever one the model name points to. Train one on its own with, say,
`python -m src.train --model cnn_plate_font`. All four are selectable live: the
upload screen has a model dropdown and the webcam's model box lists them.

`cnn_plate_font` is the reader we recommend and the default. The `emnist` pair
is the handwriting baseline it is measured against: handwriting shapes do not
carry over to printed plates, which is exactly what the comparison shows.

## Why these settings

- **Learning rate 0.001** is Adam's usual starting point; it converges in a few
  epochs on data this simple.
- **Best-validation checkpointing** guards against overfitting on the last
  epoch.
- **Fixed seed** makes results reproducible, which the Definition of Done
  requires.

## Gotchas

- **Retrain after changing geometry.** If `IMG_SIZE` or `INK_BOX` change in
  `config.py`, old weights are invalid.
- **Every reported number must come from a file this script wrote**, not a
  terminal screenshot. That's why the CSV log and comparison table exist.
- **Weights aren't committed.** A fresh clone has no `models/*.pt`; you train to
  create them.

## Feeds into

`models/<model>.pt` is loaded by `infer.py` (stage 7). The training logs and
comparison table feed the results write-up.

## Demo questions this answers

- "Show me the training code and walk me through it." → this loop: seed, load,
  train, checkpoint the best, test, log.
- "How many layers does your model have and what does each do?" → the CNN
  breakdown above.
- "What is your learning rate and why?" → 0.001, Adam's standard, converges fast
  on simple data.
