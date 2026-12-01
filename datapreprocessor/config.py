import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

PPSS_ROOT = os.environ.get("PPSS_ROOT", "/kaggle/input/ppss")
PA100K_ROOT = os.environ.get("PA100K_ROOT", "/kaggle/input/pa-100k")

DEFAULT_OUTPUT_ROOT = (
    "/kaggle/working/person_preprocessor"
    if os.path.isdir("/kaggle/working")
    else os.path.join(PROJECT_ROOT, "output")
)

OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT)
MANIFEST_ROOT = os.environ.get("MANIFEST_ROOT", os.path.join(OUTPUT_ROOT, "manifests"))
CHECKPOINT_PATH = os.environ.get(
    "CHECKPOINT_PATH",
    os.path.join(OUTPUT_ROOT, "models", "best_preprocessor.pth"),
)

YOLO_WEIGHTS = os.environ.get("YOLO_WEIGHTS", "yolov8n-seg.pt")
PREPROCESSOR_ONNX = os.environ.get(
    "PREPROCESSOR_ONNX",
    os.path.join(OUTPUT_ROOT, "models", "preprocessor.onnx"),
)

PPSS_IMAGES_SUBDIR = os.environ.get("PPSS_IMAGES_SUBDIR", "")
PPSS_MASKS_SUBDIR = os.environ.get("PPSS_MASKS_SUBDIR", "")

DINO_MODEL = os.environ.get("DINO_MODEL", "facebook/dinov2-base")
TARGET_SAMPLE_SIZE = 2500
DOMAIN_THRESHOLD = 0.72
HUMAN_LABEL_IDS = [9, 19, 29, 39, 50, 60, 62]
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
RANDOM_STATE = 42
AUGMENTATION_PROBABILITY = 0.5

IMAGE_SIZE = 640
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.0001
NUM_WORKERS = 2
PERSON_CLASS_ID = 0
YOLO_NUM_CLASSES = 80
YOLO_MASK_DIM = 32
MAX_CANDIDATES = 30

METRICS_ROOT = os.path.join(OUTPUT_ROOT, "metrics")
METRICS_PATH = os.path.join(METRICS_ROOT, "evaluation.json")
PLOT_PATH = os.path.join(METRICS_ROOT, "evaluation.png")
HISTORY_PATH = os.path.join(METRICS_ROOT, "training_history.json")