from pathlib import Path

# Root project = folder BDC-2026
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "Dataset"

TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
TEMPLATE_PATH = DATA_DIR / "submission.csv"

TRAIN_DATASET_PATH = DATA_DIR / "train_dataset.csv"
TEST_DATASET_PATH = DATA_DIR / "test_dataset.csv"
TRAIN_SPLIT_PATH = DATA_DIR / "train_split.csv"
VAL_SPLIT_PATH = DATA_DIR / "val_split.csv"

MODEL_DIR = PROJECT_DIR / "models"
SUBMISSION_DIR = PROJECT_DIR / "submissions"

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

LABEL_MAP = {
    "0_Recyclable": 0,
    "1_Electronic": 1,
    "2_Organic": 2
}

CLASS_MAP = {
    0: "Recyclable",
    1: "Electronic",
    2: "Organic"
}

CLASS_NAMES = ["Recyclable", "Electronic", "Organic"]

RANDOM_STATE = 42
VAL_SIZE = 0.2