"""Download and index the LFW (Labeled Faces in the Wild) dataset."""

from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import fetch_lfw_people

from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def download_lfw(data_home: Path = RAW_DATA_DIR) -> Path:
    """Download LFW funneled dataset via scikit-learn if not already cached.

    Returns the path to the directory containing per-identity image folders.
    """
    data_home.mkdir(parents=True, exist_ok=True)
    lfw_funneled = data_home / "lfw_home" / "lfw_funneled"
    if lfw_funneled.exists() and any(lfw_funneled.iterdir()):
        return lfw_funneled

    # Use resize=0.4 during fetch to avoid loading 10GB uncompressed float32 arrays into RAM;
    # the original 250x250 JPGs are still extracted in lfw_home/lfw_funneled.
    fetch_lfw_people(
        data_home=str(data_home),
        funneled=True,
        resize=0.4,
        min_faces_per_person=1,
        color=True,
        download_if_missing=True,
    )
    if not lfw_funneled.exists():
        raise FileNotFoundError(
            f"Expected LFW directory at {lfw_funneled}, but it was not found."
        )
    return lfw_funneled


def index_lfw_dataset(lfw_dir: Path) -> pd.DataFrame:
    """Scan LFW directory and build a metadata DataFrame of all images.

    Columns: image_path, identity, width, height, channels
    """
    records: List[Dict] = []
    person_dirs = sorted([p for p in lfw_dir.iterdir() if p.is_dir()])
    for person_dir in person_dirs:
        identity = person_dir.name
        for img_path in sorted(person_dir.glob("*.jpg")):
            with Image.open(img_path) as img:
                w, h = img.size
                mode = img.mode
            records.append(
                {
                    "image_path": str(img_path),
                    "identity": identity,
                    "width": w,
                    "height": h,
                    "mode": mode,
                }
            )
    df = pd.DataFrame(records)
    return df


def create_identity_splits(
    df: pd.DataFrame,
    min_images_per_identity: int = 2,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split identities into train, validation, and test sets with ZERO identity overlap.

    Only identities with at least `min_images_per_identity` images are kept for
    triplet training/evaluation splits (so anchor-positive pairs can be formed),
    while single-image identities can still be noted in exploration.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    counts = df["identity"].value_counts()
    eligible_identities = sorted(
        counts[counts >= min_images_per_identity].index.tolist()
    )

    rng = np.random.default_rng(random_seed)
    shuffled = np.array(eligible_identities, dtype=object)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train : n_train + n_val])
    test_ids = set(shuffled[n_train + n_val :])

    assert train_ids.isdisjoint(val_ids), "Train and Val identities overlap!"
    assert train_ids.isdisjoint(test_ids), "Train and Test identities overlap!"
    assert val_ids.isdisjoint(test_ids), "Val and Test identities overlap!"

    train_df = df[df["identity"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["identity"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["identity"].isin(test_ids)].reset_index(drop=True)

    return train_df, val_df, test_df


def prepare_and_save_splits(
    min_images_per_identity: int = 2,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download LFW, index all images, split by identity, and save CSVs."""
    lfw_dir = download_lfw()
    full_df = index_lfw_dataset(lfw_dir)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(PROCESSED_DATA_DIR / "lfw_metadata.csv", index=False)

    train_df, val_df, test_df = create_identity_splits(
        full_df,
        min_images_per_identity=min_images_per_identity,
        random_seed=random_seed,
    )
    train_df.to_csv(PROCESSED_DATA_DIR / "train_split.csv", index=False)
    val_df.to_csv(PROCESSED_DATA_DIR / "val_split.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test_split.csv", index=False)
    return full_df, train_df, val_df, test_df


if __name__ == "__main__":
    full_df, train_df, val_df, test_df = prepare_and_save_splits()
    print(f"Total images: {len(full_df)}, Unique identities: {full_df['identity'].nunique()}")
    print(
        f"Train: {len(train_df)} imgs ({train_df['identity'].nunique()} ids) | "
        f"Val: {len(val_df)} imgs ({val_df['identity'].nunique()} ids) | "
        f"Test: {len(test_df)} imgs ({test_df['identity'].nunique()} ids)"
    )
