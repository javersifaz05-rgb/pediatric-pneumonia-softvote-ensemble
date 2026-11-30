"""Central settings for the fixed pipeline. Edit paths here before running."""
import os

# ---------------------------------------------------------------------------
# Paths (Google Drive layout used in Colab; change if needed)
# ---------------------------------------------------------------------------
# Folder that holds the ORIGINAL Kermany layout:
#   chest_xray/train/{NORMAL,PNEUMONIA}, chest_xray/val/..., chest_xray/test/...
RAW_DIR = os.environ.get("CXR_RAW_DIR", "/content/drive/MyDrive/paper x-y/chest_xray")
OUT_DIR = os.environ.get("CXR_OUT_DIR", "/content/drive/MyDrive/paper x-y/fixed_outputs")

MANIFEST_CSV = os.path.join(OUT_DIR, "split_manifest.csv")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
PRED_DIR = os.path.join(OUT_DIR, "predictions")
RESULT_DIR = os.path.join(OUT_DIR, "results")

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
CLASS_NAMES = ["NORMAL", "BACTERIA", "VIRUS"]
NUM_CLASSES = 3

# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
SPLIT_SEED = 42          # fixed, so the split is reproducible
VAL_FOLDS = 10           # 1 of 10 patient-grouped folds -> ~10% validation

# ---------------------------------------------------------------------------
# Models: input size follows each backbone's native ImageNet resolution
# ---------------------------------------------------------------------------
MODELS = ["vgg16", "resnet50", "densenet121", "xception"]      # the paper's ensemble
# Optional modern backbones. They are trained only when asked for
# (python train.py --models efficientnetv2s convnexttiny) and enter only the
# extended, validation-selected analysis in evaluate.py.
EXTRA_MODELS = ["efficientnetv2s", "convnexttiny"]
ALL_MODELS = MODELS + EXTRA_MODELS
IMG_SIZE = {"vgg16": 224, "resnet50": 224, "densenet121": 224, "xception": 299,
            "efficientnetv2s": 300, "convnexttiny": 224}

# Number of backbone layers unfrozen in phase 2 (counted from the end).
# BatchNorm layers stay frozen in every backbone (see models.py).
UNFREEZE_LAYERS = {"vgg16": 4, "resnet50": 10, "densenet121": 30, "xception": 30,
                   "efficientnetv2s": 40, "convnexttiny": 30}

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEEDS = [0, 1, 2]        # multi-seed evaluation; use more if GPU time allows
BATCH_SIZE = 32
EPOCHS_FROZEN = 15
EPOCHS_FINETUNE = 35
LR_FROZEN = 1e-4
LR_FINETUNE = 1e-5
DROPOUT = 0.5
EARLY_STOP_PATIENCE = 7
REDUCE_LR = dict(factor=0.5, patience=3, min_lr=1e-7)

AUGMENTATION = dict(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True,
    vertical_flip=False,
    brightness_range=[0.9, 1.1],
    fill_mode="nearest",
)

# Border-masking check for shortcut learning (fraction of width/height
# blacked out on every side of each test image).
BORDER_MASK_FRACTION = 0.10

# ---------------------------------------------------------------------------
# Smoke test: CXR_SMOKE=1 runs 1 epoch per phase, one seed, into a separate
# output folder, just to check that the whole pipeline runs end to end.
# ---------------------------------------------------------------------------
if os.environ.get("CXR_SMOKE") == "1":
    EPOCHS_FROZEN = EPOCHS_FINETUNE = 1
    SEEDS = [0]
    OUT_DIR = OUT_DIR.rstrip("/") + "_smoke"
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    PRED_DIR = os.path.join(OUT_DIR, "predictions")
    RESULT_DIR = os.path.join(OUT_DIR, "results")
    # the split itself is shared with the real run
    print(f"[config] SMOKE TEST: 1 epoch per phase, outputs in {OUT_DIR}")

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
