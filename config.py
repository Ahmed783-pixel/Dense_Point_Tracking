"""Experiment settings. Run from the project root; restart kernels after edits."""
from pathlib import Path

TRAIN_CASE = "CASE004"
TEST_CASE = "CASE047"
NUM_TRAIN_CLIPS = 1000
NUM_TEST_CLIPS = 1000
CLIP_LENGTH = 16
PHASE_IDS = (0, 1, 2)
ALLOW_INFERRED_LABELS = True  # training only
RANDOM_SEED = 42

# Frame numbers are source IDs, not offsets into a sorted list of JPEGs.
# By default infer IDs/second from GraSP's one-second keyframe annotations.
FRAME_ID_RATES = {}  # e.g. {"CASE004": 45.0} if independently verified
TRACKER_HEIGHT = 504
TRACKER_WIDTH = 1024
TOKEN_STRIDE = 16

BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 1e-4
USE_CLASS_WEIGHTS = True

MANIFEST_DIR = Path("manifests")
MOTION_DIR = Path("Alltracker/motion_data")
CHECKPOINT_DIR = Path("checkpoints/phase_classifier")


def case_for(split):
    if TRAIN_CASE == TEST_CASE:
        raise ValueError("Training and test surgeries must be different.")
    if not PHASE_IDS or len(set(PHASE_IDS)) != len(PHASE_IDS):
        raise ValueError("Expected unique phase IDs.")
    if CLIP_LENGTH < 3 or TOKEN_STRIDE < 1 or (
        len(range(0, TRACKER_HEIGHT, TOKEN_STRIDE)),
        len(range(0, TRACKER_WIDTH, TOKEN_STRIDE)),
    ) != (32, 64):
        raise ValueError("Need >=3 frames and a sampled grid of 32 x 64.")
    return {"train": TRAIN_CASE, "test": TEST_CASE}[split]
