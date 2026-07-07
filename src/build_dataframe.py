import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.config import (
    IMG_EXTENSIONS,
    LABEL_MAP,
    CLASS_MAP,
    RANDOM_STATE,
    VAL_SIZE
)


def build_train_dataframe(train_dir: Path) -> pd.DataFrame:
    rows = []

    for class_folder in sorted(train_dir.iterdir()):
        if not class_folder.is_dir():
            continue

        folder_name = class_folder.name

        if folder_name not in LABEL_MAP:
            raise ValueError(f"Folder tidak dikenali: {folder_name}")

        label = LABEL_MAP[folder_name]
        class_name = CLASS_MAP[label]

        for image_path in class_folder.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMG_EXTENSIONS:
                rows.append({
                    "filepath": image_path.as_posix(),
                    "filename": image_path.name,
                    "label": label,
                    "class_name": class_name
                })

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("DataFrame kosong. Cek path train_dir atau struktur folder dataset.")

    return df


def build_test_dataframe(test_dir: Path, template_path: Path) -> pd.DataFrame:
    template_df = pd.read_csv(template_path)

    if "id" not in template_df.columns:
        raise ValueError("Template submission harus memiliki kolom 'id'.")

    test_files = [
        path for path in test_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS
    ]

    id_to_path = {}

    for path in test_files:
        stem = path.stem

        if stem.isdigit():
            id_to_path[int(stem)] = path.as_posix()
        else:
            id_to_path[stem] = path.as_posix()

    rows = []

    for _, row in template_df.iterrows():
        image_id = row["id"]

        if image_id in id_to_path:
            filepath = id_to_path[image_id]
        elif str(image_id).isdigit() and int(image_id) in id_to_path:
            filepath = id_to_path[int(image_id)]
        elif str(image_id) in id_to_path:
            filepath = id_to_path[str(image_id)]
        else:
            raise ValueError(f"File test untuk id {image_id} not found")

        rows.append({
            "id": image_id,
            "filepath": filepath
        })

    test_df = pd.DataFrame(rows)

    return test_df


def make_stratified_split(df: pd.DataFrame):
    train_split, val_split = train_test_split(
        df,
        test_size=VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)

    return train_split, val_split


def validate_split(train_df: pd.DataFrame, train_split: pd.DataFrame, val_split: pd.DataFrame):
    overlap = set(train_split["filepath"]) & set(val_split["filepath"])

    assert len(overlap) == 0, f"Ada overlap train-val sebanyak {len(overlap)}"
    assert len(train_split) + len(val_split) == len(train_df), "Total split tidak sama dengan total dataset"
    assert train_split.isna().sum().sum() == 0, "Ada missing value di train_split"
    assert val_split.isna().sum().sum() == 0, "Ada missing value di val_split"

    print("Split valid.")
    print("Train split:", train_split.shape)
    print("Validation split:", val_split.shape)

    print("\nTrain distribution:")
    print(train_split["label"].value_counts().sort_index())

    print("\nValidation distribution:")
    print(val_split["label"].value_counts().sort_index())