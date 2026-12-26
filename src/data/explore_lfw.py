"""Dataset exploration and visualization for LFW."""

import json
from pathlib import Path
from typing import Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.utils.config import PROCESSED_DATA_DIR, PLOTS_DIR, OUTPUTS_DIR
from src.data.download_lfw import prepare_and_save_splits


def run_exploration() -> Dict:
    """Explore LFW dataset, generate plots, and save summary statistics."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_path = PROCESSED_DATA_DIR / "lfw_metadata.csv"
    train_path = PROCESSED_DATA_DIR / "train_split.csv"
    val_path = PROCESSED_DATA_DIR / "val_split.csv"
    test_path = PROCESSED_DATA_DIR / "test_split.csv"

    if not all(p.exists() for p in [meta_path, train_path, val_path, test_path]):
        full_df, train_df, val_df, test_df = prepare_and_save_splits()
    else:
        full_df = pd.read_csv(meta_path)
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)

    counts = full_df["identity"].value_counts()
    single_image_ids = int((counts == 1).sum())
    multi_image_ids = int((counts >= 2).sum())

    summary = {
        "total_images": int(len(full_df)),
        "unique_identities": int(full_df["identity"].nunique()),
        "single_image_identities": single_image_ids,
        "multi_image_identities": multi_image_ids,
        "min_images_per_person": int(counts.min()),
        "max_images_per_person": int(counts.max()),
        "mean_images_per_person": float(counts.mean()),
        "median_images_per_person": float(counts.median()),
        "image_widths_unique": sorted(full_df["width"].unique().tolist()),
        "image_heights_unique": sorted(full_df["height"].unique().tolist()),
        "train_images": int(len(train_df)),
        "train_identities": int(train_df["identity"].nunique()),
        "val_images": int(len(val_df)),
        "val_identities": int(val_df["identity"].nunique()),
        "test_images": int(len(test_df)),
        "test_identities": int(test_df["identity"].nunique()),
    }

    with open(OUTPUTS_DIR / "lfw_exploration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 1. Class imbalance: images per person histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(counts.values, bins=50, color="#2563eb", edgecolor="white", alpha=0.85)
    ax.set_yscale("log")
    ax.set_title("LFW Class Imbalance: Images per Identity (Log Scale)")
    ax.set_xlabel("Number of Images per Person")
    ax.set_ylabel("Number of Identities (log scale)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lfw_images_per_person_hist.png", dpi=150)
    plt.close(fig)

    # 2. Top 15 identities
    top15 = counts.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top15.index.str.replace("_", " "), top15.values, color="#0ea5e9")
    ax.set_title("Top 15 Most Frequent Identities in LFW")
    ax.set_xlabel("Number of Images")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lfw_top_identities.png", dpi=150)
    plt.close(fig)

    # 3. Image dimensions
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(full_df["width"], bins=20, color="#10b981", edgecolor="white")
    axes[0].set_title("Image Width Distribution")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Count")
    axes[1].hist(full_df["height"], bins=20, color="#8b5cf6", edgecolor="white")
    axes[1].set_title("Image Height Distribution")
    axes[1].set_xlabel("Height (px)")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lfw_image_dimensions.png", dpi=150)
    plt.close(fig)

    # 4. Split distribution
    splits = ["Train", "Validation", "Test"]
    img_counts = [summary["train_images"], summary["val_images"], summary["test_images"]]
    id_counts = [summary["train_identities"], summary["val_identities"], summary["test_identities"]]
    x = np.arange(len(splits))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, img_counts, width, label="Images", color="#2563eb")
    ax.bar(x + width / 2, id_counts, width, label="Identities", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_title("Zero-Overlap Identity Splits (Train / Val / Test)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lfw_split_distribution.png", dpi=150)
    plt.close(fig)

    # 5. Sample faces grid
    sample_rows = full_df.sample(n=min(12, len(full_df)), random_state=42)
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for ax, (_, row) in zip(axes.flat, sample_rows.iterrows()):
        img = Image.open(row["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(row["identity"].replace("_", " "), fontsize=9)
        ax.axis("off")
    fig.suptitle("Sample LFW Face Images", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lfw_sample_faces.png", dpi=150)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    stats = run_exploration()
    print(json.dumps(stats, indent=2))
