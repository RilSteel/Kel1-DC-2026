import random
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

from src.config import CLASS_NAMES


def plot_class_distribution(df: pd.DataFrame):
    counts = df["class_name"].value_counts().reindex(CLASS_NAMES)

    plt.figure(figsize=(7, 5))
    plt.bar(counts.index, counts.values)
    plt.title("Distribusi Kelas Dataset Train")
    plt.xlabel("Kelas")
    plt.ylabel("Jumlah Gambar")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    percentages = counts / counts.sum() * 100
    summary_df = pd.DataFrame({
        "class_name": counts.index,
        "count": counts.values,
        "percentage": percentages.values
    })

    return summary_df


def show_sample_images(df: pd.DataFrame, n_per_class: int = 5, seed: int = 42):
    random.seed(seed)

    class_names = df["class_name"].unique()

    for class_name in sorted(class_names):
        sample_df = df[df["class_name"] == class_name].sample(
            n=min(n_per_class, len(df[df["class_name"] == class_name])),
            random_state=seed
        )

        plt.figure(figsize=(15, 3))
        plt.suptitle(f"Sample Images - {class_name}", fontsize=14)

        for i, (_, row) in enumerate(sample_df.iterrows()):
            image = Image.open(row["filepath"]).convert("RGB")

            plt.subplot(1, n_per_class, i + 1)
            plt.imshow(image)
            plt.axis("off")
            plt.title(row["filename"][:15])

        plt.tight_layout()
        plt.show()


def get_image_sizes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        image_path = row["filepath"]

        try:
            with Image.open(image_path) as img:
                width, height = img.size

            rows.append({
                "filepath": image_path,
                "filename": row["filename"],
                "label": row["label"],
                "class_name": row["class_name"],
                "width": width,
                "height": height,
                "aspect_ratio": width / height
            })

        except Exception as e:
            rows.append({
                "filepath": image_path,
                "filename": row["filename"],
                "label": row["label"],
                "class_name": row["class_name"],
                "width": None,
                "height": None,
                "aspect_ratio": None,
                "error": str(e)
            })

    return pd.DataFrame(rows)


def plot_image_size_distribution(size_df: pd.DataFrame):
    plt.figure(figsize=(7, 5))
    plt.scatter(size_df["width"], size_df["height"], alpha=0.3)
    plt.title("Distribusi Ukuran Gambar")
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.tight_layout()
    plt.show()


def plot_aspect_ratio_distribution(size_df: pd.DataFrame):
    plt.figure(figsize=(7, 5))
    plt.hist(size_df["aspect_ratio"].dropna(), bins=50)
    plt.title("Distribusi Aspect Ratio Gambar")
    plt.xlabel("Aspect Ratio")
    plt.ylabel("Jumlah Gambar")
    plt.tight_layout()
    plt.show()


def check_corrupt_images(df: pd.DataFrame):
    bad_files = []

    for path in tqdm(df["filepath"]):
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            bad_files.append((path, str(e)))

    bad_df = pd.DataFrame(bad_files, columns=["filepath", "error"])

    print("Jumlah corrupt images:", len(bad_df))

    return bad_df