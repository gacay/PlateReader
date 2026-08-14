# 09 · Live demo: webcam and upload screen

**Code:** `src/webcam.py` (live camera) and `src/app.py` (upload screen) ·
**Owner:** Haro (webcam), Javier (upload)

Both are thin shells around `read_plate` from stage 7. Neither defines any new
reading logic, so what you see on screen is exactly what the scoring script
measured.

## The upload screen: `app.py`

```
# macOS / Linux and Windows (same command)
streamlit run src/app.py
```

Drop in a plate picture (or pick a generated one from the sidebar) and see the
read, the character crops, the per-character confidence, and the billing
decision. The sidebar lets you switch model, drag the trust cutoff, set an
expected character count, and toggle the black-and-white view.

**Frame the plate.** For a photo where the plate is only part of the scene,
there is a zoom-and-position control: three sliders (zoom, horizontal, vertical)
draw a green 2:1 box on the image, and the reader scans only what's inside it,
updating as you move the sliders. A second panel shows the framed region enlarged
so you can size the plate. An **Auto-find the plate** button runs the same
`locate_plate` detector the webcam uses on the whole image and sets the three
sliders to the plate it found, so you start from a good frame and only nudge from
there; if it can't find one, it says so and you frame by hand. This is the webcam guide box for a still image, and it
fixes the "plate not found in a full photo" case: you crop to the plate yourself
instead of relying on auto-location. Leave zoom at 1.00 to scan the whole image.
There's also an "Auto threshold" checkbox that runs both binarizations and keeps
the fuller, more confident read, so you don't have to toggle robust mode by hand.

**Paste from clipboard.** Next to the file uploader is a "Paste from clipboard"
button. Because the app runs locally, the Python process reads the OS clipboard
directly (via Pillow), so you can copy an image anywhere and paste it straight in
without saving a file first. On macOS the first use may prompt for permission.

**Save this analysis.** A button beside the decision writes the same capture
bundle the webcam's `s` key writes — `frame.png`, `roi.png`, `debug.png`, the
character crops, and a `read.json` — into `results/captures/<timestamp>_upload/`.
So upload-screen tests land in the same logs as webcam tests, and the analysis
scripts that iterate `results/captures/*/` pick them up automatically. The
`read.json` records the source (file name or "clipboard"), the model, the
threshold mode, the read, the confidences, and the decision.

It's the safety net for the demo: if the projector or camera driver fails, the
upload screen runs the same functions on a still image and King has a backup
recording.

One small robustness note in the code: `show_image` handles both old and new
Streamlit versions (the `use_container_width` vs `width="stretch"` argument
rename), so the team's mix of versions all work.

## The webcam: `webcam.py`

```
# macOS / Linux
python3 -m src.webcam
python3 -m src.webcam --camera 1 --expected 6

# Windows
python -m src.webcam
python -m src.webcam --camera 1 --expected 6
```

The demo has to run on a picture nobody has seen, and a webcam does that better
than a file upload because the picture doesn't exist until you capture it. It
wraps stages 3–8 in a frame loop and adds three things:

1. **A guide box.** The user holds the card inside a fixed rectangle. That box
   is our stand-in for finding the plate inside a full photo, which the kickoff
   says we are not building. Its shape matches the generated plates so a card
   fills it naturally. It is centred and shaped **2:1**, matching a real US
   plate. The camera requests its highest resolution and applies a 2x digital
   zoom (keys `[` `]`); each frame is then downscaled to a fixed working width
   (~1000 px), which keeps the window small and, importantly, keeps the overlay
   text a readable size and detection stable. Everything outside the box is
   dimmed so the scan area stands out, the controls are listed down the
   middle-left, and a generic license-plate graphic below the feed shows the
   detected letters (green once the read settles).

   The box **shape** matters more than it sounds. Character finding drops blobs
   shorter than 30% of the box height, so a box much taller than the plate makes
   the characters a small fraction of the box and they get filtered out. A wide,
   short box was forgiving; a 4:3 box (far taller than a 2:1 plate) stopped
   detecting letters. The 2:1 box matches the plate, so the characters fill it
   and pass the filter. Each character is labelled
   with its prediction on top of its confidence; confident (green) labels sit
   above the character box and low-confidence (red) ones below, so adjacent
   labels don't overlap. Confidences drop the leading zero to save space
   (`.95`), except a perfect `1.00`.
2. **Reads every third frame**, not every frame. Reading every frame wastes
   effort and makes the display jump.
3. **A vote across recent frames** (`FrameVote`), so the read settles instead of
   flickering.

### The `FrameVote` class

A single frame is noisy: autofocus hunts, hands shake, a passing shadow shifts
the threshold. `FrameVote` holds the last 7 reads and only shows a settled
answer when enough of them agree. It votes on the character count first, then on
each position independently, so one bad character in one frame doesn't throw
away the whole read. This also mirrors a real gate camera, where a car sits in
front of the lens for several seconds. (It's stretch story ST-2 in the kickoff,
pulled in here.)

### Keyboard controls

| Key | Does |
|---|---|
| `q` | quit |
| `space` | force a read of the current frame right now |
| `s` | save the frame, the crops, and the read into `results/captures/` |
| `f` | freeze the frame so the audience can examine it |
| `d` | toggle the black-and-white debug view (character row band drawn in magenta) |
| `m` | toggle mirror (flip the image left-to-right) |
| `t` | toggle threshold: robust (adaptive + glare suppression, default) vs plain Otsu |
| `l` | toggle plate localization: find the plate rectangle first, then read only inside it (default on; shown in cyan in debug) |
| `[` `]` | zoom out / in (digital zoom, starts at 2x) |

### Mirroring (the selfie-flip fix)

Laptop cameras usually hand us a **mirrored** image, the way a selfie looks. On
a plate that means the text comes in backwards, so the reader tries to classify
reversed characters and the read never settles ("characters keep changing").

The loop flips the frame horizontally by default (`cv2.flip(frame, 1)`) so both
the display and the reader see the plate the right way round. If your camera is
already un-mirrored and the fix makes it backwards, turn it off with `--no-mirror`
or press `m` live. Toggling `m` also clears the vote window, since the old votes
were taken on the other orientation.

### Plate localization

The guide box is usually much bigger than the plate, so it also catches your
fingers, the bezel, and the room, and the reader fires boxes on all of it. With
localization on (default, toggle `l`), the reader first finds the plate rectangle
inside the box and reads only there; the located rectangle is drawn in cyan in the
debug view (`d`). If it can't find a plate, it reads the whole box as before. This
is the fix for the "firing all over the box" behaviour on hand-held plates. The
upload screen has a matching "Locate plate first" checkbox.

Because the letters are found *inside* the located plate, the magenta row-band
lines in the debug view are drawn only across the plate rectangle, so they sit
inside the cyan box rather than running across the whole scan area. If the row
band ever looks like it's outside the plate, localization didn't fire on that
frame (no cyan box), and the reader is reading the whole guide box.

### Robust threshold mode

For real plates under uneven light, the webcam defaults to a **robust** binarization
profile (adaptive threshold plus glare suppression) instead of plain global Otsu.
Press `t` to toggle it; the mode is shown at the bottom-left of the banner. This
is the fix for glare like the DRKBLCK capture: plain Otsu turns a sun spot into a
solid bar that merges the letters, and the robust mode removes it. The upload
screen exposes the same thing as a "Robust binarization" checkbox. Details and
the measured comparison are in
[presentationInfo/16_real_world_findings.md](presentationInfo/16_real_world_findings.md).

`save_capture` writes the frame, the region of interest, a `debug.png` (the
black-and-white image the reader saw, with the character boxes and the magenta
row band drawn on it), each character crop, and a `read.json` for the write-up.
Saving the debug frame next to the raw one means a bad read comes with its own
explanation.

## Gotchas (and demo failure planning)

- **Camera won't open.** On macOS, allow camera access for your terminal in
  System Settings → Privacy & Security → Camera. On Windows, close anything else
  using the camera. Try `--camera 1` for a second camera.
- **Room lighting won't match ours.** The adaptive threshold (stage 3) handles
  most of it; test under bright, dim, and glare before the demo.
- **Autofocus blur.** Hold the card still for ~2 seconds.
- **One bad frame never kills the demo.** The loop catches exceptions per frame
  and keeps going.
- If the webcam can't resolve characters at all, the upload screen is still a
  complete demo, and we say plainly why the webcam didn't make it.

## The plate-photo rule

Only ever point the webcam at a plate card you printed or a vehicle you own.
Plate numbers are personal data; scraped or secretly captured plate imagery is a
zero on the project. See section 11 of the kickoff document.

## Demo questions this answers

- "Read a plate you've never seen." → the webcam, live.
- "Show me a failure." → the deliberate failure card, or a dim/tilted card,
  with the debug view (`d`) showing whether it was a cutting or reading problem.
