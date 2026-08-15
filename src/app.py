"""
The upload screen.

Run:
    streamlit run src/app.py

Drop in a plate picture and see the read, the character crops, the confidence
per character, and the billing decision. It calls the same read_plate function
the webcam uses, so what you see here is what the live demo does.
"""

from datetime import datetime
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import streamlit as st

# Allow "streamlit run src/app.py" to find the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import LOW_CONFIDENCE, PLATES, RESULTS, TRUST_CUTOFF  # noqa: E402
from src.decide import decide  # noqa: E402
from src.infer import read_plate  # noqa: E402
from src.model import DEFAULT_MODEL, MODEL_NAMES  # noqa: E402
from src.segment import draw_boxes  # noqa: E402
from src.webcam import render_plate_banner  # noqa: E402  shared plate look with the live demo


def grab_clipboard_image():
    """
    Read an image off the OS clipboard. The Streamlit app runs locally, so the
    Python process can reach the real clipboard via Pillow. Returns a grayscale
    array, or None with a reason.
    """
    try:
        from PIL import Image, ImageGrab
    except Exception as exc:                       # pragma: no cover
        return None, f"Pillow not available: {exc}"
    try:
        clip = ImageGrab.grabclipboard()
    except Exception as exc:
        return None, f"Clipboard read failed: {exc}"
    if isinstance(clip, list):                     # a list of file paths
        clip = Image.open(clip[0]) if clip else None
    if clip is None:
        return None, "No image on the clipboard. Copy an image first, then paste."
    return np.asarray(clip.convert("L")), None


def save_analysis(full_image, crop, read, call, source, model_name, threshold_mode):
    """
    Write the same capture bundle the webcam's `s` key writes, into
    results/captures/, so upload-screen tests land in the same logs.
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = RESULTS / "captures" / f"{stamp}_upload"
    folder.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(folder / "frame.png"), full_image)
    cv2.imwrite(str(folder / "roi.png"), crop)

    if read.binary is not None:
        dbg = cv2.cvtColor(read.binary, cv2.COLOR_GRAY2BGR)
        for box, conf in zip(read.boxes, read.confidences):
            colour = (60, 200, 60) if conf >= LOW_CONFIDENCE else (60, 60, 230)
            cv2.rectangle(dbg, (box.x, box.y),
                          (box.x + box.w, box.y + box.h), colour, 1)
        if read.row_band is not None:
            hh = dbg.shape[0]
            t = max(0, min(hh - 1, int(read.row_band[0])))
            b = max(0, min(hh - 1, int(read.row_band[1])))
            cv2.line(dbg, (0, t), (dbg.shape[1], t), (255, 0, 255), 1)
            cv2.line(dbg, (0, b), (dbg.shape[1], b), (255, 0, 255), 1)
        cv2.imwrite(str(folder / "debug.png"), dbg)

    for i, cr in enumerate(read.crops):
        cv2.imwrite(str(folder / f"char_{i}_{read.text[i]}.png"), cr)

    payload = {
        "captured": stamp,
        "screen": "upload",
        "source": source,
        "model": model_name,
        "threshold_mode": threshold_mode,
        "read": read.text,
        "confidences": [round(c, 4) for c in read.confidences],
        "plate_confidence": round(read.plate_confidence, 4),
        "characters_found": len(read.text),
        "used_fallback": bool(read.used_fallback),
        "plate_located": bool(read.plate_rect),
        "plate_rect": list(read.plate_rect) if read.plate_rect else None,
        "decision": call.action,
        "reason": call.reason,
    }
    (folder / "read.json").write_text(json.dumps(payload, indent=2))
    return folder

st.set_page_config(page_title="Meridian plate reader", layout="wide")


def show_image(image, caption=None, channels="RGB"):
    """
    Display an image at full column width.

    Streamlit renamed this argument. Newer versions want width="stretch" and
    older ones want use_container_width=True. The team runs a mix of machines,
    so we try the new name and fall back rather than pinning everyone to one
    Streamlit version.
    """
    try:
        st.image(image, caption=caption, channels=channels, width="stretch")
    except TypeError:
        st.image(image, caption=caption, channels=channels, use_container_width=True)


st.title("Meridian plate reader")
st.caption("Team HJHJ · ISM 6642 · reads letters and digits from a cropped plate image")
st.caption(
    ":green[Green] = confident, billable  ·  :red[Red] = low-confidence character  ·  "
    ":orange[Amber] = sent to a person for review"
)

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox(
        "Model", MODEL_NAMES, index=MODEL_NAMES.index(DEFAULT_MODEL),
        format_func=lambda m: {
            "mlp_emnist": "MLP · EMNIST (handwriting)",
            "cnn_emnist": "CNN · EMNIST (handwriting)",
            "mlp_plate_font": "MLP · Plate font",
            "cnn_plate_font": "CNN · Plate font",
        }.get(m, m))
    cutoff = st.slider("Trust cutoff", 0.50, 0.99, float(TRUST_CUTOFF), 0.01,
                       help="Reads at or above this confidence are billed automatically.")
    expected = st.number_input("Expected characters (0 means no expectation)",
                               min_value=0, max_value=12, value=0)
    locate = st.checkbox(
        "Locate plate first",
        value=False,
        help="Find the plate rectangle inside the image and read only there. Turn "
             "on when the picture has clutter (fingers, background) around the plate.")
    auto_thresh = st.checkbox(
        "Headline uses the better of the two reads",
        value=True,
        help="The panels below always show both plain and robust binarization. "
             "With this on, the headline read and billing decision use whichever of "
             "the two is fuller and more confident. Off uses the plain read.")

    st.divider()
    st.subheader("No file handy?")
    sample_dir = PLATES / "clean"
    samples = sorted(sample_dir.glob("*.png"))[:10] if sample_dir.exists() else []
    sample_choice = st.selectbox(
        "Use a generated plate", ["none"] + [p.name for p in samples]
    )

up_col, paste_col = st.columns([3, 1])
with up_col:
    uploaded = st.file_uploader("Plate image", type=["png", "jpg", "jpeg", "bmp"])
with paste_col:
    st.write("")  # vertical spacer to line the button up with the uploader
    st.write("")
    if st.button("Paste from clipboard"):
        img, why = grab_clipboard_image()
        if img is None:
            st.warning(why)
        else:
            st.session_state["pasted"] = img
            st.session_state["pasted_at"] = datetime.now().strftime("%H:%M:%S")

image = None
source = None
if uploaded is not None:
    data = np.frombuffer(uploaded.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    source = uploaded.name
elif st.session_state.get("pasted") is not None:
    image = st.session_state["pasted"]
    source = f"clipboard {st.session_state.get('pasted_at', '')}".strip()
elif sample_choice != "none":
    path = sample_dir / sample_choice
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    source = sample_choice

if image is None:
    st.info("Upload a plate image, paste one from the clipboard, or pick a "
            "generated one in the sidebar.")
    st.stop()

# Frame the plate: zoom and position a 2:1 box, then read only inside it. This is
# the webcam guide box for a still image, and it fixes the "plate not found in a
# full photo" case, because the user crops to the plate before the read runs.
H, W = image.shape[:2]
st.divider()
st.subheader("Frame the plate")
st.caption("Press Auto-find, or move the green box over the plate and shrink it "
           "so the plate fills it. The right panel shows the framed plate at full "
           "size — that is exactly what gets scanned. It reads automatically.")

# Slider positions live in session_state so the Auto-find button can set them.
st.session_state.setdefault("zoom", 1.00)
st.session_state.setdefault("pos_x", 0.5)
st.session_state.setdefault("pos_y", 0.5)

if st.button("Auto-find the plate"):
    from src.segment import locate_plate
    rect = locate_plate(image)
    if rect is not None:
        rx, ry, rw, rh = rect
        st.session_state.zoom = float(min(1.0, max(0.12, rw / W)))
        st.session_state.pos_x = float(min(1.0, max(0.0, (rx + rw / 2) / W)))
        st.session_state.pos_y = float(min(1.0, max(0.0, (ry + rh / 2) / H)))
        st.success("Found a likely plate and framed it — nudge the sliders if needed.")
    else:
        st.warning("Couldn't auto-locate a plate. Frame it with the sliders below.")

fc1, fc2, fc3 = st.columns(3)
with fc1:
    zoom = st.slider("Box size (smaller = zoom in)", 0.12, 1.00, step=0.01, key="zoom")
with fc2:
    pos_x = st.slider("Move box  left  ◀ ▶  right", 0.0, 1.0, step=0.01, key="pos_x")
with fc3:
    pos_y = st.slider("Move box  up  ▲ ▼  down", 0.0, 1.0, step=0.01, key="pos_y")

if zoom >= 0.999:
    x0, y0, cw, ch = 0, 0, W, H
else:
    cw = min(W, max(24, int(W * zoom)))
    ch = min(H, max(12, int(cw / 2.0)))          # 2:1, a US plate shape
    x0 = max(0, min(W - cw, int(pos_x * W - cw / 2)))
    y0 = max(0, min(H - ch, int(pos_y * H - ch / 2)))

crop = image[y0:y0 + ch, x0:x0 + cw]

frame_left, frame_right = st.columns(2)
with frame_left:
    preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(preview, (x0, y0), (x0 + cw, y0 + ch), (0, 200, 0), max(2, W // 250))
    show_image(preview, caption="Whole image — slide the box onto the plate",
               channels="BGR")
with frame_right:
    target_w = 480
    scale = target_w / max(crop.shape[1], 1)
    big = cv2.resize(crop, (target_w, max(1, int(crop.shape[0] * scale))),
                     interpolation=cv2.INTER_NEAREST)
    show_image(big, caption="Framed plate (this is what gets scanned)")

# Read the crop both ways, always. The two panels below show each one; the
# headline uses the better of the two when auto_thresh is on, else the plain read.
exp = expected if expected > 0 else None
read_plain = read_plate(crop, model_name, exp, robust=False, locate=locate)
read_robust = read_plate(crop, model_name, exp, robust=True, locate=locate)
if auto_thresh:
    read = max((read_plain, read_robust),
               key=lambda rd: (len(rd.text) >= 4, round(rd.plate_confidence, 3)))
else:
    read = read_plain
call = decide(read.text, read.plate_confidence, cutoff, read.used_fallback, exp)

# Headline: the plate, the read, and the decision, all at the top. This is the
# part a reviewer looks at first, so it leads.
st.divider()
hero_plate, hero_read = st.columns([3, 2])

with hero_plate:
    plate_img = render_plate_banner(720, read.text or "------",
                                    call.action == "bill", height=180)
    show_image(plate_img, channels="BGR")

with hero_read:
    st.markdown(f"## `{read.display()}`")
    m1, m2, m3 = st.columns(3)
    m1.metric("Plate confidence", f"{read.plate_confidence:.3f}")
    m2.metric("Mean confidence", f"{read.mean_confidence:.3f}")
    m3.metric("Characters", len(read.text))
    if call.action == "bill":
        st.success(f"BILL automatically — {call.reason}")
    else:
        st.warning(f"SEND to a person — {call.reason}")
    if read.used_fallback:
        st.error("Cutting fell back to equal columns. Treat this read with care.")

    threshold_mode = "auto" if auto_thresh else "plain"
    if st.button("Save this analysis"):
        folder = save_analysis(image, crop, read, call, source, model_name, threshold_mode)
        st.success(f"Saved to results/captures/{folder.name}")

# What the reader saw, both ways side by side, each with the black and white view
# the model actually read. No toggle: you see the plain and the robust result at
# once and can tell which one the picture needs.
st.divider()
st.subheader("What the reader saw")
st.caption("The same framed plate read two ways. Default (Otsu) on the left, "
           "robust (adaptive threshold plus glare suppression) on the right. Each "
           "shows the boxes it found and the black and white image the model read.")

saw_left, saw_right = st.columns(2)
for panel, title, rd in ((saw_left, "Default", read_plain),
                         (saw_right, "Robust binarization", read_robust)):
    with panel:
        st.markdown(f"**{title}** — `{rd.display()}`  ·  conf {rd.plate_confidence:.2f}")
        labels = [f"{c}" for c in rd.text]
        show_image(draw_boxes(crop, rd.boxes, labels), channels="BGR")
        if rd.binary is not None:
            show_image(rd.binary, caption="Black and white (what the model read)")

st.divider()
st.subheader("Character by character")

if read.crops:
    cols = st.columns(len(read.crops))
    for col, crop, ch, conf in zip(cols, read.crops, read.text, read.confidences):
        with col:
            show_image(crop)
            if conf < LOW_CONFIDENCE:
                st.markdown(f"**:red[{ch}]**  \n{conf:.2f}")
            else:
                st.markdown(f"**{ch}**  \n{conf:.2f}")
else:
    st.error("No characters were found. The picture may be too dark, too small, or not a plate.")

st.divider()
st.caption(
    "Character crops go through the same sizing function the training data used. "
    "A confidence below "
    f"{LOW_CONFIDENCE:.2f} is marked in brackets rather than hidden."
)
