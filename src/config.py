"""
Settings shared by every stage of the pipeline.

Nothing here is computed. It is a single place to change a number so that
training and inference cannot drift apart. If you edit IMG_SIZE or INK_BOX
you must retrain, because the saved weights assume these values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths. Everything is relative to the repository root so the code works from
# a clean clone no matter where the repo sits on disk.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"            # EMNIST archives, downloaded, never committed
PLATES = DATA / "plates"      # generated plate images, one folder per condition
PROCESSED = DATA / "processed"  # tensors written by the rebuild step
FONT_CHARS = DATA / "fonts"   # rendered printed characters
MODELS = ROOT / "models"      # saved weights
RESULTS = ROOT / "results"    # metrics, charts, confusion matrix

for _d in (RAW, PLATES, PROCESSED, FONT_CHARS, MODELS, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# The 36 classes we care about: digits 0-9 then capital letters A-Z.
# Index position in this string IS the class label the model predicts.
# ---------------------------------------------------------------------------
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

# ---------------------------------------------------------------------------
# Image geometry. These three numbers are the contract between training and
# inference. Stage 5 (normalize.py) is the only place they are applied.
# ---------------------------------------------------------------------------
IMG_SIZE = 28   # final square field handed to the model
INK_BOX = 20    # the character is scaled to fit inside this box, then centered
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5

# ---------------------------------------------------------------------------
# Plate generation
# ---------------------------------------------------------------------------
PLATE_W = 520
PLATE_H = 110
PLATE_FONT_SIZE = 96
PLATE_CHAR_GAP = 6
PLATES_PER_CONDITION = 200
CONDITIONS = ("clean", "blurred", "noisy", "tilted", "dim")

# Plate text layout. Change this to match the cards you actually print.
# "L" means a letter, "D" means a digit.
PLATE_LAYOUT = "LLLDDD"

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4     # small L2 penalty to keep weights honest
EPOCHS = 20             # more headroom; early stopping cuts it short if val plateaus
PATIENCE = 5            # epochs without val improvement before we stop
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1

# Per-epoch augmentation applied to the training set. Small on purpose: the
# glyph shape is the signal, so we perturb position and softness but do not
# scramble the character.
AUG_ROTATION = 6                # ± degrees
AUG_TRANSLATE = 0.08            # fraction of image side
AUG_SCALE = (0.90, 1.10)
AUG_BLUR_P = 0.30
AUG_NOISE_P = 0.30
AUG_NOISE_STD = 0.04            # in the normalized [-1, 1] range

# ---------------------------------------------------------------------------
# Inference and the business rule
# ---------------------------------------------------------------------------
LOW_CONFIDENCE = 0.60   # characters below this are flagged in the output
TRUST_CUTOFF = 0.85     # plates below this go to a human, see decide.py

# Cost inputs for the business case. The review cost is our own assumption,
# not a number the client gave us. Section 8 of the kickoff document says so.
VEHICLES_PER_DAY = 4_200
READS_PER_YEAR = VEHICLES_PER_DAY * 365
COST_WRONG_BILL = 8.50
COST_HUMAN_REVIEW = 0.09
