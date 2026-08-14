# Real-world failure analysis

What happened when we pointed the webcam at photos of real US plates (from
r/LicensePlates on a phone/tablet screen), and why. The captured frames are in
[real_world_examples/](real_world_examples/). This is strong material for the
"show me a failure" and "what are your limits" parts of the demo, because every
failure here traces to a decision we made on purpose.

For the engineering and methodology findings from the same testing — box
geometry, resolution, the measured threshold results, the three models, and how
industry ALPR compares — see
[17_engineering_findings.md](17_engineering_findings.md).

The one-sentence version: **the reader was scoped and trained for cropped,
logo-free plates rendered in a plain bold font, and these real plates are none of
those things.** The failures confirm the scope rather than reveal bugs.

## The three plates

### 1. W15EGUY — Florida (`01_W15EGUY_detected.png`, `02_W15EGUY_settling.png`)

Read: `IHI5QFDY`, confidence 0.62, sent to review. `W` was found at 0.93, but
the middle of the plate produced a cluster of low-confidence boxes (0.32, 0.55,
0.57).

What went wrong, by stage:

- **Stage 4 (cutting) is the main culprit.** Florida plates carry an **orange +
  flower graphic in the middle of the plate**, right in the character row. Our
  segmenter labels every blob of connected pixels and keeps anything that passes
  a height/width/area filter. The logo passes those filters, so it becomes one
  or more phantom "characters." That's the run of low-confidence boxes over the
  center. It also boxed part of the "SUNSHINE STATE" slogan at the bottom.
- **Unstable count → the vote never settles.** In `02`, the banner shows
  `... (characters keep changing)`. Because the logo and the glare on the phone
  screen make the blob count jump frame to frame, the frame vote can't get four
  frames to agree, so it shows nothing. That is the "not even detected at first"
  you saw: not a crash, the vote correctly refusing to commit to a moving target.
- **Scope.** The kickoff says explicitly we do not read state names, stickers,
  frames, or slogans, and our generated training plates have no center graphic.
  A logo in the character row is squarely outside what we built for.

### 2. WEED MAN — Pennsylvania (`03_WEEDMAN.png`)

Read: `HETDXHH`, confidence 0.67, sent to review. `W→H`, `M→H`, `A→H`, `N→H`.

- **Stage 6 (reading) is the main culprit: a font-domain gap.** PA plates use a
  specific embossed state font, and the characters here are **blue**, not black.
  Our model learned on EMNIST handwriting plus plain DejaVu-Bold renders. Blue
  strokes turn to mid-gray, thinning them after threshold, and the state font's
  shapes don't match what the model has seen. Wide letters take the worst hit:
  `W` and `M` collapse toward `H`. These are reading errors, not cutting errors,
  because the boxes are roughly in the right places.
- **Two words / a space.** "WEED MAN" has a gap. We sort left-to-right and
  concatenate, so a space just becomes wider spacing. That part held up; the
  letters themselves were the problem.

### 3. GOLFHPY — New Jersey (`04_GOLFHPY.png`)

Read: `GGNFHYY`, confidence 0.63, sent to review. Closer: `G` (0.95) and `F`
(1.00) were right, but `O→G` (0.22), `H→N`, and a doubled `Y` crept in.

- **Yes, the background is a real cause.** NJ plates have a **graduated
  yellow-to-cream background** (darker at the top, lighter at the bottom). Our
  webcam path thresholds with a single global Otsu cutoff, which picks one value
  for the whole image. On a gradient, one cutoff is wrong somewhere: it eats part
  of a stroke here, merges two there. The 0.22 on `O` and the split/merge errors
  are exactly what uneven thresholding produces.
- **This is the most fixable one.** The pipeline already has an adaptive,
  per-region threshold; the webcam just doesn't use it by default (only as a
  fallback when an expected count is given). Running adaptive here would likely
  help a lot. See "What we could do" below.

### 4. DRKBLCK — glare on a high-contrast plate (`05_DRKBLCK_view.png`, `05_DRKBLCK_debug.png`)

This one is the most instructive, because the plate is **easy**: white text on a
solid black background, the highest contrast you can ask for. A human reads
`DRKBLCK` instantly. The reader still failed, and the debug view shows why.

- **A specular sun spot splits the plate.** A bright glare band runs across the
  middle. After a single global threshold, that bright strip flips to "ink" or
  washes the strokes out locally, so the plate reads as **two separate zones**
  with a gap through the characters.
- **The row band then anchors in the wrong place.** You can see it in the debug
  capture: the magenta band sits in the glare gap rather than on the text,
  because the glare produced tall bright blobs that mislead the tallest-blob
  seeding.
- **Root cause: uneven illumination, not contrast.** The plate has plenty of
  contrast; what it doesn't have is *even* lighting. A single global cutoff is
  right for the dark half and wrong for the glare half. This is the same family
  as the NJ gradient, but localized and more severe.

The good news the debug view gave us: the magenta band made the failure legible
at a glance. That's exactly what it's for.

### 5. NOSHADE and the clutter problem (`06_NOSHADE_frame.png`, `06_NOSHADE_debug.png`, `06_NOSHADE_locate_before_after.png`)

Pointing the webcam at a hand-held plate exposed the biggest issue: **the guide
box is far larger than the plate.** It also contains fingers on both sides, the
phone bezel, and the room. The debug view shows the plate as a small clean patch
in a sea of noise, and the character detector fires boxes all over it — on
finger edges, reflections, and the bezel. The row band even latched onto the
full-height finger blobs instead of the plate row.

The fix, which is how real ALPR works, is to **find the plate rectangle first,
then read only inside it.** `locate_plate` in `segment.py` does this: it keeps
only character-shaped blobs, groups them into horizontal lines, takes the line
that spans the most width, drops height outliers and blobs separated by a big gap
(a hand off to the side), and returns the bounding box. Segmentation then crops
to that rectangle, so the fingers and background are never read.

Measured on the NOSHADE capture: without localization the reader found 9 boxes,
including a phantom character on the finger to the left; with localization it
found 7, all inside the located plate rectangle (drawn in cyan in the debug
view). When it can't find a plate, it reads the whole box as before, so it never
regresses. It's on by default in the webcam and toggled live with `l`.

This is best-effort classical CV, not a trained detector, so it doesn't fire on
every plate (a plate with a wide word gap can defeat the run-trimming, and it
falls back).

#### Why we had to add this

The project deliberately scoped plate *location* out of the pipeline (kickoff
1.3): "we are not finding the plate inside a full photo... we assume the plate is
already cropped, or held inside the box drawn on the webcam screen." The guide box
*was* the plate-location step. That assumption held for a printed card that fills
the box, but it broke the moment we pointed a hand-held phone at the camera:

- The plate fills only the middle third of the guide box. The rest is fingers,
  the phone bezel, and the room behind.
- Stage 3 thresholds that whole region, so stage 4 sees blobs everywhere and
  reads characters off fingers and reflections (`06_NOSHADE_debug.png`).
- The row-band guard couldn't save it, because the fingers are full-height blobs
  that out-rank the plate characters and capture the band.

In other words, the coarse guide box stopped being a good stand-in for plate
location as soon as the input was realistic. We either had to tell users to fill
the box exactly (fragile) or actually locate the plate. So we added the
lightweight localizer: it helps when it fires and does no harm when it doesn't.
The complete fix is a fixed, well-lit gate camera where the plate fills the frame,
which is the deployment assumption anyway.

#### Retest across all captures

We reran the localizer on all 23 saved captures with the webcam profile (adaptive
+ glare suppression), comparing character boxes found with localization off vs on
(`07_locate_all_captures_montage.png`):

- It located a plate in **10 of 23** captures. On those it consistently trimmed
  edge clutter, dropping phantom characters read off fingers at the sides.
- On the **13** it could not localize (mostly the dim after-10pm laptop frames,
  where there aren't enough clean character blobs to be sure), it fell back and
  produced the **exact same** boxes as before. Not one regressed.
- Total character boxes across all captures dropped from 166 to 155, entirely
  from the located cases; the misses were unchanged by construction.

That is the property we want from a best-effort step: a clear win when confident,
and provably no harm when not.

## Root causes, grouped

Five threads run through all three:

1. **Plate graphics and slogans in the character row** (FL orange logo). Stage 4
   can't tell a logo from a letter, so it invents characters. Biggest single
   cause of the W15EGUY mess.
2. **Global vs adaptive thresholding** (NJ gradient, PA blue-on-white). A single
   global cutoff fails on graduated or colored backgrounds. The fix already
   exists in the code; it's just not the webcam default.
3. **Font-domain gap** (PA/FL/NJ state fonts, embossing, color). The model saw
   handwriting and plain bold renders, not embossed state fonts. Wide letters
   (`W`, `M`) confuse toward `H`.
4. **Capture conditions.** These are photos of glossy phone/tablet screens in a
   dim room: glare, reflections, moiré, backlight, handheld shake, and a small
   plate inside a busy scene. Every one of those degrades the threshold and the
   frame-to-frame stability.
5. **Frame-vote instability is a symptom, not a cause.** When the blob count
   fluctuates, the vote refuses to settle. That's the guard working as designed;
   it would rather show nothing than commit to a flickering read.

## Why this is the expected result, not a bug

The project was deliberately scoped (kickoff sections 1.3 and 3.1) to:

- assume the plate is already cropped, with no plate-location step;
- ignore state names, stickers, frames, and slogans;
- train and test on plates **we generate**: 3 letters then 3 digits, a plain
  bold font, one solid background, no logo.

Every real plate above breaks at least two of those assumptions. So the honest
read is: the reader does what it was built to do on the inputs it was built for,
and these captures map the exact edge of that envelope. That is a stronger thing
to say in the demo than pretending it's a general ALPR system.

## What we could do (ranked, for the "4 more weeks" slide)

1. **Use the adaptive threshold on the webcam by default**, or add a live toggle.
   Cheapest win, and it directly targets the NJ-gradient and PA-color cases.
   - **Done:** the webcam now defaults to a robust profile (adaptive + glare
     suppression) and toggles it live with `t`. See the methodology section
     below for the measured before/after.
2. **Reject non-character blobs** in stage 4 by shape: a logo tends to be squarer
   and more filled than a letter, so an aspect-ratio and fill-ratio test could
   drop the Florida orange without touching real characters.
   - **Done, in part:** stage 4 now includes a *row-alignment* filter
     (`dominant_row_band` in `segment.py`). It keeps only blobs on the main
     character row and drops the state name above and the slogan below, which is
     what tripped up the California "CRABLGZ" plate. It does not yet reject an
     in-row logo like the Florida orange; that still needs the shape test above.
3. **Train on real plate fonts**, not just DejaVu. Open plate-font sets exist;
   mixing them in would close much of the `W→H`, `M→H` gap.
4. **Plate localization**, so the system finds and tight-crops the plate inside
   the frame instead of relying on a hand-held guide box. This also removes the
   frames and slogans that leak into the current crop.

## Methodology: making thresholding illumination-robust

The through-line of NJ, PA, and DRKBLCK is the same: **stage 3 (thresholding) is
the weak link on real captures, not the model.** A single global Otsu cutoff
assumes even lighting, and real captures never have it. The methodology fix is to
make binarization tolerant of uneven light, in ranked order of cost vs payoff.

**0. Align the code with the design (a real gap we found).** The kickoff and
`docs/03` both say webcam frames should use the **adaptive Gaussian** threshold,
which picks a cutoff per small region. The code does not: `read_plate` runs the
global Otsu path and only falls back to adaptive when an expected character count
is given and the count is wrong. So the live demo has been reading with the wrong
method. Making the webcam use adaptive by default is the single highest-value
change, and it directly targets the DRKBLCK glare and the NJ gradient.

**1. Adaptive (local) thresholding, with a live toggle.** Beyond fixing the
default, a key that flips Otsu vs adaptive lets us show the difference on the
DRKBLCK plate during the demo: the glare gap closes when the threshold goes
local.

**2. Illumination flattening (flat-field correction) before thresholding.**
Estimate the slow-varying background with a large-kernel blur or a morphological
opening, then divide or subtract it out. This removes the sun spot's gradient so
even a global threshold behaves. Cheap, well-understood, and it stacks with
adaptive.

**3. CLAHE (contrast-limited adaptive histogram equalization).** Equalizes local
contrast before thresholding, so one bright patch stops dominating the histogram
Otsu reads. Useful when the glare is strong but not saturated.

**4. Specular-highlight masking.** Detect near-saturated pixels (values close to
255) that form large blobs, and mask or inpaint them so they can't become false
ink or mislead the row band. This is the targeted fix for a true sun spot.

**5. Row-band robustness under a split.** If the blobs form two vertical clusters
(a glare gap between them), pick the cluster with the widest horizontal coverage
rather than the tallest blob. This is a backstop; fixing the threshold (0–2)
usually removes the split before the band ever sees it.

### What we implemented, and what testing told us

All six ideas are in the code. `to_binary` now takes `adaptive`, `flatten`,
`clahe`, and `suppress_specular` flags; `read_plate` exposes a single `robust`
switch; the webcam defaults to robust and toggles it live with `t`; the upload
screen has a checkbox; and the row band picks the wider cluster when glare splits
the plate.

Then we tested the combinations on a glare plate (white text on black with a
saturated band) and a gradient plate. The result was not what "turn everything
on" would suggest:

| Threshold profile | Glare plate (want 7) | Clean plate (want 6) |
|---|---|---|
| Plain Otsu | 0 (glare bar merges the letters) | 6 |
| Adaptive only | 0 | 6 |
| Adaptive + flatten | 0 | 6 |
| Adaptive + CLAHE | 0 | 6 |
| **Adaptive + glare suppression** | **7** | **6** |
| All four | 1 (over-processed) | 6 |

So the shipped **robust** profile is **adaptive threshold + glare suppression**.
Illumination flattening and CLAHE are implemented and available as `to_binary`
flags, but they are left out of the default bundle because they over-processed
high-contrast plates and broke the very case they were meant to fix. That is a
better story for the report than "we enabled four filters": we implemented all
four, measured them, and shipped the two that actually helped.

For the report, the honest framing is that our thresholding was tuned and tested
on clean generated plates, where global Otsu is fine, and these captures show the
first place it breaks: uneven real-world light. The fix is standard document- and
plate-binarization practice, it plugs into stage 3 (`to_binary`), and we chose
the specific combination by measurement, not by guessing.

## How to use this in the demo

- These are ready-made "show me a failure" cases. For each, say whether it's a
  **cutting** error (FL logo, NJ gradient merges) or a **reading** error (PA
  font). That's the exact distinction the instructor asks about.
- Press `d` in the webcam to show the binary image live. On the FL plate you'll
  see the logo survive as blobs; on the NJ plate you'll see the gradient
  threshold eat strokes. The debug view makes the root cause visible.
- Then hold up one of our **generated** plates and let it settle to green, to
  show the contrast between in-scope and out-of-scope inputs.
- Save any frame with `s`; it writes to `results/captures/` with the crops and
  the read, so these become evidence in the results summary.
