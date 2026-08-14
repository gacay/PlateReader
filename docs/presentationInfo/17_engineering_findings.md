# Engineering findings from real-world testing

Companion to [16_real_world_findings.md](16_real_world_findings.md). That file
catalogues specific plates that failed and why. This one records what we learned
*building and tuning the live tool* — the design decisions, the measurements, and
how the whole approach compares to what industry does. It's the "lessons learned,
limitations, and future work" material for the report and the demo.

The one-line lesson: **on real captures, the bottleneck is the picture, not the
model.** Almost every failure traced to capture quality or the geometry of how we
framed the plate, not to the classifier.

## 1. The capture is worst-case, and there's a better path

We tested by displaying real plates on a phone and pointing the webcam at the
screen. That is the single worst way to get an image: glare and backlight
blowout, the webcam's auto-exposure darkening the room to fight the bright
screen, moiré, reflections, and low effective resolution — all to recapture an
image that was already perfect as a file.

Finding: for a plate that already exists as a digital image, skip the camera and
feed the file to the upload screen (`streamlit run src/app.py`). It reads at full
resolution with none of the glare. The webcam is the right tool only for a
physical plate or card. This reframes "the reader is inaccurate" as "photographing
a screen is lossy," which is a capture problem, not a model problem.

## 2. Guide-box geometry controls detection more than expected

Character finding drops any blob shorter than 30% of the box height. That single
rule drove several live behaviours we had to learn the hard way:

- **A box much taller than the plate stops detecting letters.** A 4:3 box around
  a 2:1 US plate makes the characters a small fraction of the box height, and
  they fall under the 30% floor. We had briefly set the box to 4:3 on request and
  it stopped reading — the fix was to match the plate at **2:1**.
- **A box much bigger than the plate under-detects.** When the plate sat small
  inside an oversized box, its characters were below the floor and only a few
  were found. Shrinking the box (and adding a 2x digital zoom) makes the plate
  fill the frame so the full plate is segmented. On three captures this took the
  detected character count from 3-5 up to 7-9 (a 7-character plate).

Takeaway for the write-up: the box shape and size are not cosmetic — they set the
scale of the characters relative to the size filter, and getting them wrong looks
exactly like "the model can't read." The box is now centred and 2:1 to match a
real plate.

## 3. Resolution and display are separate from reading quality

We tried requesting maximum camera resolution (4K) and scaling the window down to
fit. It backfired: the overlay text became tiny, frame rate dropped, and
detection got less stable — with no accuracy gain, because the classifier
normalises every character to 28x28 regardless of capture resolution.

Finding: decouple capture from display. Capture at a sensible resolution, then
downscale each frame to a fixed working width (~1000 px) for reading, drawing,
and display. The window stays small, the text stays readable, detection stays
stable, and nothing is lost because 28x28 is the real bottleneck. More megapixels
do not buy accuracy here.

## 4. Thresholding: we measured the combinations instead of guessing

Real captures have uneven light (glare, gradients, colour). We implemented four
preprocessing options (adaptive threshold, illumination flattening, CLAHE, glare
suppression) and tested them on a glare plate and a gradient plate. The result was
counter-intuitive: **adaptive + glare suppression** recovered the glare case (0
to 7 characters found), while adding flattening and CLAHE *broke* it (down to 1).
So the shipped "robust" profile is the two that worked; the other two are
available but off by default. The full table is in
[16_real_world_findings.md](16_real_world_findings.md). The point for the report:
we chose the combination by measurement, not by turning everything on.

## 5. Plate localization helps when confident, never hurts

Because the guide box is bigger than the plate, the reader fired boxes on fingers
and background. We added a localizer that finds the character row and reads only
there. Across all 44 saved captures it located a plate in about 10, trimmed the
clutter on those, and on the rest it fell back to the whole box with identical
output — zero regressions. Best-effort classical CV: a clear win when it fires,
provably no harm when it doesn't. Details and the before/after are in file 16.

## 6. Three models, including a printed-font specialist

We now train three classifiers side by side:

- **MLP** — a fast fully-connected baseline.
- **CNN** — the shipped model, trained on EMNIST handwriting plus rendered fonts.
- **CNN (Plate Font)** — the same CNN architecture trained on a font-only dataset
  (`chars_font.npz`) of printed characters, no handwriting, from an expanded set
  of bold/condensed/DIN-like faces. It targets the printed lettering real plates
  use.

`setup_all` trains all three and scores each, so the comparison table shows them
together, and all three are selectable live in the webcam and the upload screen.
This directly probes the domain-gap hypothesis: does training on printed fonts
instead of handwriting read real plates better? The comparison is itself a result
worth presenting.

## 6b. The real root cause: the model is fed degraded crops it never trained on

This is the most important finding, and it explains why every model struggles on
real plates and why the fonts-only CNN (Plate Font) failed hardest.

The CNN (Plate Font) model trains cleanly — 99.6% on its own test set — and its
training data is correct: solid, well-formed printed characters
(`09_font_training_samples.png`). But we compared what the model actually
*receives* from a real plate against what it trained on
(`08_real_crop_vs_training.png`), and the gap is stark:

- **Training samples:** clean, solid, bold characters.
- **Real character crops:** thin, broken, fragmented outlines. On a dim,
  low-contrast capture, thresholding turns the strokes into wisps that barely
  connect.

A model trained only on solid characters has no chance of reading broken ones.
The regular CNN tolerates it a little because EMNIST handwriting gave it exposure
to messy, varied shapes; the fonts-only model has none of that buffer, so it is
the most brittle of the three. So "train on plate fonts to read plates better"
backfired: removing the handwriting variety made the model *less* robust to the
degraded crops real captures actually produce.

The lesson: the dominant error on real plates is not the font the model learned,
it's that the **thresholded, normalised crop is degraded** before the model ever
sees it. Two fixes follow from that, and they are more promising than more
training on clean fonts:

1. **Make the crop solid before the model sees it** — thicken and reconnect thin
   strokes in segmentation (morphological dilate/close), so a weak threshold
   still yields a readable character. Helps every model, no retraining.
2. **Train on degraded characters** — augment the rendered fonts with thinning,
   breaking, and erosion so the training data resembles a real thresholded crop.
   Then the model learns to read the wisps.

This is also a strong, honest result for the report: we built the plate-font
model, measured it, found it overfits, and traced the true cause to degraded
input rather than the font — which is a more useful conclusion than a number.

## 7. What industry does, and why our pipeline has a ceiling

Our approach — threshold to black-and-white, cut individual characters, classify
each with a CNN — is a classic 2000s-era ALPR pipeline. Production systems
(OpenALPR/Rekor, Plate Recognizer, Hikvision) replaced every stage with deep
learning:

- **Detection** is a trained object detector (YOLO/SSD), not contour finding.
- **Reading is segmentation-free.** A CRNN (CNN + LSTM + CTC loss) or an
  attention/transformer OCR reads the whole plate string at once, so there is no
  character-cutting step to fail, and touching or stylised characters are handled
  natively.
- **No binarisation.** The network reads the grey image directly and learns to be
  robust to glare and colour, so there is no fragile Otsu-vs-adaptive choice.
  That is the deeper reason "pressing t sometimes helps": binarisation is the
  wrong tool, and no single threshold is right for every plate.
- **Training data** is large sets of real plates plus synthetic augmentation with
  real state fonts, not handwriting.

So the honest ceiling on our accuracy is the architecture itself, which the
project scoped deliberately (generated plates, plain font). Being able to state
precisely why the classical pipeline is limited, and what production systems do
instead, is a strong point for the "thinking" part of the grade.

## 8. Two levers for accuracy, and an honest testing note

Accuracy on real plates is bounded by two things:

1. **Image clarity** — the model reads a 28x28 silhouette, so a degraded image
   gives a degraded read. The fix is capture: use the upload path for digital
   images, and better lighting / an external camera for physical plates.
2. **Font domain** — even a perfectly clear real plate uses a font the model
   never trained on. The fix is training data: the CNN (Plate Font) model, or a
   real plate-font/plate-image dataset.

Testing honesty, worth stating plainly: the **segmentation** (where characters
are found) is testable offline on saved images, and we ran it across all 44
captures with zero empty results. The **live camera** and the **actual character
reads** need a camera and the trained model on the machine, so those were
verified by the operator, not in the offline harness. Keeping that line clear is
part of reporting results we can reproduce.

## Future work, ranked

1. Use the digital image directly (upload path) whenever the plate is already a
   file — biggest accuracy win for zero engineering.
2. Train on real plate fonts / plate images to close the font-domain gap.
3. Replace the classifier with a segmentation-free CRNN + CTC reader — the
   industry approach, and the real path past the architecture ceiling.
4. A trained plate detector to replace the guide box, for true "find the plate in
   a photo" capability.
