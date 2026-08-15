"""
Live webcam reading.

The demo has to run on a picture nobody has seen. A webcam does that better
than a file upload, because the picture does not exist until the moment we take
it.

This adds 3 things on top of the normal reading path: a frame loop, a guide box
so the user knows where to hold the card, and a vote across the last few frames
so the read settles instead of flickering.

Run:
    python -m src.webcam
    python -m src.webcam --camera 1 --expected 6

Keys:
    q       quit
    space   force a read of the current frame right now
    s       save the frame, the crops, and the read into results/
    f       freeze the frame
    d       toggle the black and white debug view (row band drawn in magenta)
    m       toggle mirror (on by default, since laptop cameras flip the image)
    t       toggle threshold: robust (adaptive + glare suppression, the default)
            vs plain global Otsu
    l       toggle plate localization: find the plate rectangle first and read
            only inside it (on by default). Shown in cyan in the debug view.
    [ ]     zoom out / in (digital zoom, starts at 2x)

Click the MODEL box at the bottom right to switch between the CNN and the MLP
live, without restarting. Both models stay in memory, so the switch is instant.

Only ever point this at a plate card you printed or a vehicle you own. See the
rule about plate photos in the kickoff document.
"""

import argparse
import json
import time
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np

from .config import LOW_CONFIDENCE, MODELS as MODELS_DIR, RESULTS, TRUST_CUTOFF
from .decide import decide
from .infer import load_model, read_plate
from .model import DEFAULT_MODEL, MODEL_NAMES

GREEN = (60, 200, 60)
YELLOW = (40, 200, 240)
RED = (60, 60, 230)
MAGENTA = (255, 0, 255)
CYAN = (230, 230, 0)

# Short labels for the model dropdown.
MODEL_LABELS = {
    "mlp_emnist": "MLP EMNIST",
    "cnn_emnist": "CNN EMNIST",
    "mlp_plate_font": "MLP PLATE",
    "cnn_plate_font": "CNN PLATE",
}
GREY = (170, 170, 170)


class FrameVote:
    """
    Hold the last few reads and agree on one answer.

    A single frame is noisy. Autofocus hunts, hands shake, and a passing shadow
    changes the threshold. Voting over a short window fixes almost all of it,
    and it matches how a real gate camera works, since a car sits in front of it
    for several seconds.
    """

    def __init__(self, window: int = 7, agree: int = 4, min_confidence: float = 0.70):
        self.window = window
        self.agree = agree
        self.min_confidence = min_confidence
        self.reads = deque(maxlen=window)

    def push(self, text: str, mean_conf: float) -> None:
        self.reads.append((text, mean_conf))

    def settled(self):
        """
        Return (text, confidence, reason) if the window agrees, else (None, 0, why).
        """
        if len(self.reads) < self.agree:
            return None, 0.0, "warming up"

        lengths = Counter(len(t) for t, _ in self.reads)
        best_len, len_votes = lengths.most_common(1)[0]
        if len_votes < self.agree:
            return None, 0.0, "character count keeps changing"

        same_length = [(t, c) for t, c in self.reads if len(t) == best_len]

        # Vote on each position on its own. One bad character in one frame
        # should not throw away the whole read.
        voted = []
        for i in range(best_len):
            counts = Counter(t[i] for t, _ in same_length)
            char, votes = counts.most_common(1)[0]
            if votes < self.agree:
                return None, 0.0, "characters keep changing"
            voted.append(char)

        confidence = float(np.mean([c for _, c in same_length]))
        if confidence < self.min_confidence:
            return None, confidence, f"confidence {confidence:.2f} is too low"

        return "".join(voted), confidence, "settled"

    def reset(self) -> None:
        self.reads.clear()


def roi_rect(frame_w: int, frame_h: int, width_frac: float = 0.45,
             aspect: float = 2 / 1):
    """
    Where the guide box sits on screen.

    Centred, and shaped 2:1 to match a real US plate (12 by 6 inches). That is
    taller than the old wide-and-short box, which sat a little short on real
    plates, but not as tall as a 4:3 box: a box much taller than the plate makes
    the characters a small fraction of the box height, and the size filter then
    drops them, which is why an over-tall box stops detecting letters.

    The box is our stand-in for finding the plate inside a photo, which the
    kickoff document says we are not building. Its shape matches the generated
    plates so a card fills it naturally.
    """
    w = int(frame_w * width_frac)
    h = int(w / aspect)
    x = (frame_w - w) // 2
    y = (frame_h - h) // 2
    return x, y, w, h


def draw_overlay(frame, box, read, settled_text, settled_conf, reason, fps):
    """Draw the guide box, the character boxes, and the status line."""
    x, y, w, h = box

    # Dim everything outside the scan box so the central box is highlighted.
    # We darken the whole frame, then paste the untouched scan region back on
    # top, so only the area we actually read stays at full brightness.
    darkened = (frame.astype(np.float32) * 0.45).astype(np.uint8)
    darkened[y:y + h, x:x + w] = frame[y:y + h, x:x + w]
    frame[:] = darkened

    colour = GREEN if settled_text else YELLOW
    cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)

    if read is not None:
        for cbox, ch, conf in zip(read.boxes, read.text, read.confidences):
            cx, cy = x + cbox.x, y + cbox.y
            high = conf >= LOW_CONFIDENCE
            char_colour = GREEN if high else RED
            cv2.rectangle(frame, (cx, cy), (cx + cbox.w, cy + cbox.h), char_colour, 1)

            # Confidence text: keep 1.00 as-is, otherwise drop the leading zero to
            # save space (0.95 -> .95).
            conf_txt = "1.00" if conf >= 0.995 else f"{conf:.2f}"[1:]

            # Letter on top of its confidence. High-confidence (green) reads sit
            # above the box, low-confidence (red) sit below, so the two don't fight
            # for the same strip of pixels above the plate.
            if high:
                conf_y = cy - 6
                letter_y = conf_y - 18
                if letter_y < 14:                       # no room above, drop below
                    letter_y = cy + cbox.h + 18
                    conf_y = letter_y + 16
            else:
                letter_y = cy + cbox.h + 18
                conf_y = letter_y + 16

            cv2.putText(frame, ch, (cx, letter_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, char_colour, 1)
            cv2.putText(frame, conf_txt, (cx, conf_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, char_colour, 1)

    if settled_text:
        label = f"{settled_text}   {settled_conf:.2f}"
        cv2.putText(frame, label, (x, y - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2)
        call = decide(settled_text, settled_conf, TRUST_CUTOFF)
        action_colour = GREEN if call.action == "bill" else YELLOW
        cv2.putText(frame, call.action.upper(), (x + w - 90, y - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, action_colour, 2)
    else:
        live = read.text if read is not None and read.text else "..."
        cv2.putText(frame, f"{live}  ({reason})", (x, y - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)

    # Controls as a vertical list on the middle-left, over the dimmed margin.
    controls = [
        "q - quit", "space - read", "s - save", "f - freeze",
        "d - debug", "m - mirror", "t - threshold", "l - locate", "[ ] - zoom",
    ]
    line_h = 24
    top = frame.shape[0] // 2 - (len(controls) * line_h) // 2
    cv2.putText(frame, f"{fps:.0f} fps", (14, top - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    for i, label in enumerate(controls):
        cv2.putText(frame, label, (14, top + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)
    return frame


def render_plate_banner(width: int, text: str, settled: bool, height: int = 160) -> np.ndarray:
    """
    Draw a generic license plate showing the detected letters.

    This sits below the camera view. It is a plain rendering, not a real state
    plate, so it just shows what the reader currently believes the plate says.
    Green text once the read has settled, grey while it is still deciding.
    """
    PLATE_FACE = (238, 242, 244)   # cream, BGR
    PLATE_EDGE = (150, 96, 32)     # navy blue border, BGR
    banner = np.full((height, width, 3), 28, dtype=np.uint8)  # match the dark window

    pw, ph = int(width * 0.52), int(height * 0.66)
    px, py = (width - pw) // 2, (height - ph) // 2
    cv2.rectangle(banner, (px, py), (px + pw, py + ph), PLATE_FACE, -1)
    cv2.rectangle(banner, (px, py), (px + pw, py + ph), PLATE_EDGE, 3)
    cv2.rectangle(banner, (px + 7, py + 7), (px + pw - 7, py + ph - 7), PLATE_EDGE, 1)

    cv2.putText(banner, "DETECTED PLATE", (px + 6, py - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, PLATE_FACE, 1)

    show = text if text else "------"
    txt_colour = (46, 150, 46) if settled else (70, 70, 70)   # green when settled

    # Shrink the text until it fits inside the plate face.
    scale, thickness = ph / 42.0, 3
    (tw, th), _ = cv2.getTextSize(show, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    while tw > pw - 34 and scale > 0.6:
        scale -= 0.1
        (tw, th), _ = cv2.getTextSize(show, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)

    tx, ty = px + (pw - tw) // 2, py + (ph + th) // 2
    cv2.putText(banner, show, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, scale, txt_colour, thickness)
    return banner


def _inside(x: int, y: int, rect) -> bool:
    """True if the point sits inside a (x1, y1, x2, y2) rectangle."""
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def draw_model_menu(view, banner_top: int, width: int, current: str,
                    models: list, is_open: bool) -> dict:
    """
    Draw a click-to-open model dropdown in the banner, right of the plate.

    OpenCV windows have no native dropdown, so we draw one and let the mouse
    callback in run() react to clicks. Returns a map of clickable regions in
    full-view coordinates: {"__header__": rect, "<model>": rect, ...}.
    """
    rects = {}
    box_w, box_h = 178, 34
    x2 = width - 24
    x1 = x2 - box_w
    hy1 = banner_top + 58
    hy2 = hy1 + box_h

    cv2.putText(view, "MODEL", (x1, hy1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)
    cv2.rectangle(view, (x1, hy1), (x2, hy2), (60, 60, 60), -1)
    cv2.rectangle(view, (x1, hy1), (x2, hy2), (205, 205, 205), 1)
    caret = "^" if is_open else "v"
    cv2.putText(view, f"{MODEL_LABELS.get(current, current.upper())}   {caret}",
                (x1 + 12, hy2 - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
    rects["__header__"] = (x1, hy1, x2, hy2)

    # When open, the options stack upward, over the bottom of the video.
    if is_open:
        for i, name in enumerate(models):
            oy2 = hy1 - i * box_h - 4
            oy1 = oy2 - box_h
            active = name == current
            cv2.rectangle(view, (x1, oy1), (x2, oy2),
                          (46, 110, 46) if active else (45, 45, 45), -1)
            cv2.rectangle(view, (x1, oy1), (x2, oy2), (205, 205, 205), 1)
            cv2.putText(view, MODEL_LABELS.get(name, name.upper()), (x1 + 12, oy2 - 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
            rects[name] = (x1, oy1, x2, oy2)
    return rects


def save_capture(frame, roi, read, settled_text, settled_conf, robust=None):
    """Write the frame, the crops, and the read to results/captures."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = RESULTS / "captures" / stamp
    folder.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(folder / "frame.png"), frame)
    cv2.imwrite(str(folder / "roi.png"), roi)

    # Also save the debug frame: the black-and-white image the reader actually
    # saw, with the character boxes and the magenta row band drawn on it. This
    # is what explains a bad read, so it belongs next to the raw frame.
    if read is not None and read.binary is not None:
        dbg = cv2.cvtColor(read.binary, cv2.COLOR_GRAY2BGR)
        for cbox, ch, conf in zip(read.boxes, read.text, read.confidences):
            colour = GREEN if conf >= LOW_CONFIDENCE else RED
            cv2.rectangle(dbg, (cbox.x, cbox.y),
                          (cbox.x + cbox.w, cbox.y + cbox.h), colour, 1)
        if read.row_band is not None:
            hh = dbg.shape[0]
            t = max(0, min(hh - 1, int(read.row_band[0])))
            b = max(0, min(hh - 1, int(read.row_band[1])))
            cv2.line(dbg, (0, t), (dbg.shape[1], t), MAGENTA, 1)
            cv2.line(dbg, (0, b), (dbg.shape[1], b), MAGENTA, 1)
        cv2.imwrite(str(folder / "debug.png"), dbg)

    if read is not None:
        for i, crop in enumerate(read.crops):
            cv2.imwrite(str(folder / f"char_{i}_{read.text[i]}.png"), crop)

    payload = {
        "captured": stamp,
        "frame_read": read.text if read else "",
        "frame_confidences": [round(c, 4) for c in (read.confidences if read else [])],
        "settled_read": settled_text or "",
        "settled_confidence": round(settled_conf, 4),
        "used_fallback": bool(read.used_fallback) if read else False,
        "threshold_mode": ("robust" if robust else "plain") if robust is not None else "unknown",
        "plate_located": bool(read.plate_rect) if read else False,
        "plate_rect": list(read.plate_rect) if read and read.plate_rect else None,
    }
    (folder / "read.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved to {folder}")


def digital_zoom(frame, zoom: float):
    """
    Crop the centre of the frame and scale it back up, a plain digital zoom.

    At 2x the plate looks twice as big, so it can be held further from the lens
    and still fill the guide box, and the characters land on more pixels.
    """
    if zoom <= 1.0:
        return frame
    h, w = frame.shape[:2]
    cw, ch = int(w / zoom), int(h / zoom)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = frame[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def run(camera: int = 0, model_name: str = DEFAULT_MODEL, expected: int = None,
        every: int = 3, window: int = 7, agree: int = 4,
        mirror: bool = True, robust: bool = True, locate: bool = True,
        zoom: float = 2.0) -> None:
    """The main loop."""
    load_model(model_name)  # warm the weights before the first frame

    cap = cv2.VideoCapture(camera)
    # Ask for the highest resolution the camera will give (4K if it can, else it
    # falls back to 1080p or whatever it supports). More capture detail on the
    # plate, independent of how big we draw the window.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Camera resolution: {int(actual_w)}x{int(actual_h)}")

    # Downscale every captured frame to this working width. This keeps the window
    # a small, consistent size, keeps the overlay text readable, and keeps
    # detection stable, while the camera still captures at high resolution so the
    # downsample is clean. Reading the ~1000 px frame is plenty for a 28x28 model.
    WORK_WIDTH = 1000

    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera {camera}.\n"
            "On macOS, allow camera access for your terminal in System Settings, "
            "Privacy and Security, Camera. On Windows, close any other app using "
            "the camera. Try --camera 1 if you have more than one."
        )

    vote = FrameVote(window=window, agree=agree)
    frame_no, frozen, debug = 0, False, False
    last_read, last_frame = None, None
    # Laptop cameras usually hand us a mirrored (selfie) image, so the plate
    # reads backwards. Flip it left-to-right so both the display and the reader
    # see the plate the right way round. Press m to toggle if your camera is
    # not mirrored.
    fps, last_time = 0.0, time.time()

    # The clickable model dropdown. `menu` holds its open/closed state and the
    # clickable regions, refreshed every frame. The mouse callback switches the
    # active model live; both models stay cached in memory, so it is instant.
    model_choices = list(MODEL_NAMES)
    menu = {"open": False, "rects": {}}

    def on_mouse(event, mx, my, flags, param):
        nonlocal model_name
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        rects = menu["rects"]
        if "__header__" in rects and _inside(mx, my, rects["__header__"]):
            menu["open"] = not menu["open"]
            return
        if menu["open"]:
            for name in model_choices:
                if name in rects and _inside(mx, my, rects[name]):
                    if not (MODELS_DIR / f"{name}.pt").exists():
                        print(f"No weights for {name}. Train it: python -m src.train --model {name}")
                    elif name != model_name:
                        model_name = name
                        vote.reset()          # old votes were on the other model
                        print(f"Model switched to {name}")
                    menu["open"] = False
                    return
            menu["open"] = False

    cv2.namedWindow("Meridian plate reader")
    cv2.setMouseCallback("Meridian plate reader", on_mouse)

    print("Hold a printed plate card inside the box. Press q to quit.")
    print("Click the MODEL box (bottom right) to switch models live.")

    while True:
        if not frozen:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera feed.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)   # 1 = flip horizontally
            if zoom > 1.0:
                frame = digital_zoom(frame, zoom)
            if frame.shape[1] != WORK_WIDTH:  # downscale to the working size
                new_h = int(frame.shape[0] * WORK_WIDTH / frame.shape[1])
                frame = cv2.resize(frame, (WORK_WIDTH, new_h),
                                   interpolation=cv2.INTER_AREA)
            last_frame = frame.copy()
        else:
            frame = last_frame.copy()

        h, w = frame.shape[:2]
        box = roi_rect(w, h)
        x, y, bw, bh = box
        roi = frame[y:y + bh, x:x + bw]

        frame_no += 1
        force = False

        if frame_no % every == 0 or force:
            try:
                last_read = read_plate(roi, model_name, expected,
                                       robust=robust, locate=locate)
                if last_read.text:
                    vote.push(last_read.text, last_read.mean_confidence)
            except Exception as exc:  # never let one bad frame kill the demo
                print(f"Frame skipped: {exc}")

        settled_text, settled_conf, reason = vote.settled()

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        view = draw_overlay(frame, box, last_read, settled_text, settled_conf, reason, fps)
        if debug and last_read is not None and last_read.binary is not None:
            binary = cv2.cvtColor(last_read.binary, cv2.COLOR_GRAY2BGR)
            binary = cv2.resize(binary, (bw, bh))
            view[y:y + bh, x:x + bw] = cv2.addWeighted(view[y:y + bh, x:x + bw], 0.25,
                                                       binary, 0.75, 0)
            # Debug only: draw the character row band in magenta. When a plate was
            # located, the letters live inside it, so the band lines only span the
            # plate rectangle's width — they should sit inside the cyan box, not
            # run across the whole scan area.
            if last_read.row_band is not None:
                sx = bw / max(last_read.binary.shape[1], 1)
                scale = bh / max(last_read.binary.shape[0], 1)
                top = min(y + bh, max(y, y + int(last_read.row_band[0] * scale)))
                bot = min(y + bh, max(y, y + int(last_read.row_band[1] * scale)))
                if last_read.plate_rect is not None:
                    px, _, pw2, _ = last_read.plate_rect
                    lx0, lx1 = x + int(px * sx), x + int((px + pw2) * sx)
                else:
                    lx0, lx1 = x, x + bw
                cv2.line(view, (lx0, top), (lx1, top), MAGENTA, 1)
                cv2.line(view, (lx0, bot), (lx1, bot), MAGENTA, 1)
                cv2.putText(view, "row band", (lx0 + 4, max(y + 12, top - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, MAGENTA, 1)
            # Debug only: the located plate rectangle in cyan. Everything outside
            # it was masked out before reading.
            if last_read.plate_rect is not None:
                sx = bw / max(last_read.binary.shape[1], 1)
                sy = bh / max(last_read.binary.shape[0], 1)
                px, py, pw2, ph2 = last_read.plate_rect
                cv2.rectangle(view, (x + int(px * sx), y + int(py * sy)),
                              (x + int((px + pw2) * sx), y + int((py + ph2) * sy)), CYAN, 2)
                cv2.putText(view, "plate", (x + int(px * sx) + 4,
                            max(y + 12, y + int(py * sy) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, CYAN, 1)

        # Below the camera view, show a generic plate with the detected letters.
        plate_text = settled_text or (last_read.text if last_read is not None else "")
        banner = render_plate_banner(view.shape[1], plate_text, bool(settled_text))
        view = np.vstack([view, banner])

        # Draw the model dropdown into the banner and record its click regions.
        banner_top = view.shape[0] - banner.shape[0]
        menu["rects"] = draw_model_menu(view, banner_top, view.shape[1],
                                        model_name, model_choices, menu["open"])

        # Threshold + locate + zoom indicators, bottom-left of the banner.
        mode = "robust (adaptive + glare suppression)" if robust else "plain (Otsu)"
        cv2.putText(view, f"threshold: {mode}   (t)", (20, banner_top + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(view, f"locate plate: {'on' if locate else 'off'}   (l)     "
                    f"zoom: {zoom:.1f}x   ([ ])",
                    (20, banner_top + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Meridian plate reader", view)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord(" "):
            last_read = read_plate(roi, model_name, expected, robust=robust)
            if last_read.text:
                vote.push(last_read.text, last_read.mean_confidence)
        if key == ord("s"):
            save_capture(frame, roi, last_read, settled_text, settled_conf, robust)
        if key == ord("f"):
            frozen = not frozen
            print("Frozen" if frozen else "Live")
        if key == ord("d"):
            debug = not debug
        if key == ord("m"):
            mirror = not mirror
            vote.reset()   # old votes were on the other orientation
            print("Mirror on" if mirror else "Mirror off")
        if key == ord("t"):
            robust = not robust
            vote.reset()   # the thresholded shapes just changed
            print("Threshold: robust" if robust else "Threshold: plain (Otsu)")
        if key == ord("l"):
            locate = not locate
            vote.reset()
            print("Locate plate: on" if locate else "Locate plate: off")
        if key == ord("]"):
            zoom = min(4.0, round(zoom + 0.5, 1))
            print(f"Zoom: {zoom}x")
        if key == ord("["):
            zoom = max(1.0, round(zoom - 0.5, 1))
            print(f"Zoom: {zoom}x")

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Read plates from a live webcam.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument("--expected", type=int, default=None,
                        help="expected character count, turns on the fallback split")
    parser.add_argument("--every", type=int, default=3, help="read every Nth frame")
    parser.add_argument("--window", type=int, default=7, help="how many reads vote")
    parser.add_argument("--agree", type=int, default=4, help="how many must agree")
    parser.add_argument("--no-mirror", action="store_true",
                        help="do not flip the frame; use if your camera is not mirrored")
    parser.add_argument("--plain", action="store_true",
                        help="start in plain global-Otsu threshold mode instead of robust")
    parser.add_argument("--no-locate", action="store_true",
                        help="do not localize the plate first; read the whole guide box")
    parser.add_argument("--zoom", type=float, default=2.0,
                        help="digital zoom factor (default 2.0; 1.0 turns it off)")
    args = parser.parse_args()
    run(args.camera, args.model, args.expected, args.every, args.window, args.agree,
        mirror=not args.no_mirror, robust=not args.plain, locate=not args.no_locate,
        zoom=args.zoom)


if __name__ == "__main__":
    main()
