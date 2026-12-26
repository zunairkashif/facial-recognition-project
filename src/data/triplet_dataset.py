"""Custom PyTorch Datasets, PK Batch Sampler, and Triplet Mining Strategies."""

from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from PIL import Image
from torchvision import transforms


def build_transforms(image_size: int = 96, is_train: bool = True) -> transforms.Compose:
    """Build standard preprocessing and augmentation transforms."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


def validate_triplet(anchor_id: str, positive_id: str, negative_id: str) -> bool:
    """Verify that anchor and positive share identity while negative differs."""
    return (anchor_id == positive_id) and (anchor_id != negative_id)


class LFWTripletDataset(Dataset):
    """Custom PyTorch Dataset that yields (anchor, positive, negative) image triplets."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
        triplets_per_epoch: Optional[int] = None,
        seed: int = 42,
    ):
        self.df = df.reset_index(drop=True)
        self.transform = transform or build_transforms(is_train=True)
        self.rng = np.random.default_rng(seed)

        self.identity_to_indices: Dict[str, List[int]] = {}
        for idx, ident in enumerate(self.df["identity"]):
            self.identity_to_indices.setdefault(ident, []).append(idx)

        self.valid_identities = [
            ident for ident, idxs in self.identity_to_indices.items() if len(idxs) >= 2
        ]
        if len(self.valid_identities) < 2:
            raise ValueError(
                "LFWTripletDataset requires at least 2 identities with >= 2 images each."
            )

        self.all_identities = list(self.identity_to_indices.keys())
        self.length = triplets_per_epoch or len(self.df)

    def __len__(self) -> int:
        return self.length

    def _load_image(self, path: str) -> torch.Tensor:
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img)

    def sample_triplet_indices(self, idx: int) -> Tuple[int, int, int]:
        """Sample (anchor_idx, positive_idx, negative_idx) with guaranteed validity."""
        anchor_id = self.valid_identities[idx % len(self.valid_identities)]
        pos_candidates = self.identity_to_indices[anchor_id]
        a_idx, p_idx = self.rng.choice(pos_candidates, size=2, replace=False)

        neg_id = anchor_id
        while neg_id == anchor_id:
            neg_id = self.all_identities[int(self.rng.integers(0, len(self.all_identities)))]
        neg_candidates = self.identity_to_indices[neg_id]
        n_idx = int(self.rng.choice(neg_candidates))

        assert validate_triplet(
            self.df.loc[a_idx, "identity"],
            self.df.loc[p_idx, "identity"],
            self.df.loc[n_idx, "identity"],
        )
        return int(a_idx), int(p_idx), int(n_idx)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a_idx, p_idx, n_idx = self.sample_triplet_indices(idx)
        anchor = self._load_image(self.df.loc[a_idx, "image_path"])
        positive = self._load_image(self.df.loc[p_idx, "image_path"])
        negative = self._load_image(self.df.loc[n_idx, "image_path"])
        return anchor, positive, negative


class LFWImageDataset(Dataset):
    """Dataset returning (image_tensor, label_int, identity_str, image_path)."""

    def __init__(self, df: pd.DataFrame, transform: Optional[transforms.Compose] = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform or build_transforms(is_train=False)
        self.identities = sorted(self.df["identity"].unique().tolist())
        self.id_to_label = {ident: i for i, ident in enumerate(self.identities)}
        self.labels = [self.id_to_label[ident] for ident in self.df["identity"]]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as img:
            img = img.convert("RGB")
            tensor = self.transform(img)
        return tensor, self.labels[idx], row["identity"], row["image_path"]


class PKBatchSampler(Sampler):
    """Samples P identities and K images per identity for each mini-batch."""

    def __init__(
        self,
        labels: List[int],
        p_identities: int = 16,
        k_samples: int = 4,
        num_batches: int = 100,
        seed: int = 42,
    ):
        self.labels = np.array(labels)
        self.p = p_identities
        self.k = k_samples
        self.num_batches = num_batches
        self.rng = np.random.default_rng(seed)

        self.label_to_indices: Dict[int, np.ndarray] = {}
        for lbl in np.unique(self.labels):
            idxs = np.where(self.labels == lbl)[0]
            if len(idxs) >= 2:
                self.label_to_indices[int(lbl)] = idxs
        self.valid_labels = list(self.label_to_indices.keys())

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            chosen_labels = self.rng.choice(
                self.valid_labels,
                size=min(self.p, len(self.valid_labels)),
                replace=False,
            )
            batch_indices: List[int] = []
            for lbl in chosen_labels:
                idxs = self.label_to_indices[int(lbl)]
                replace = len(idxs) < self.k
                selected = self.rng.choice(idxs, size=self.k, replace=replace)
                batch_indices.extend(selected.tolist())
            yield batch_indices


def mine_batch_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.5,
    strategy: str = "semi-hard",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mine (anchor, positive, negative) embedding triplets from a batch.

    Strategies:
        - "easy": selects negatives where d(a, n) >= d(a, p) + margin (fallback: farthest negative)
        - "semi-hard": selects negatives where d(a, p) < d(a, n) < d(a, p) + margin
                       (fallback: closest negative with d(a, n) > d(a, p), else hardest negative)
        - "hard": selects the hardest negative (argmin_n d(a, n)) and hardest positive (argmax_p d(a, p))
    """
    if strategy not in {"easy", "semi-hard", "hard"}:
        raise ValueError(f"Unknown mining strategy: {strategy}")

    # Pairwise Euclidean distance matrix
    dist_mat = torch.cdist(embeddings, embeddings, p=2)
    n = embeddings.size(0)

    anchors, positives, negatives = [], [], []

    for i in range(n):
        same_mask = (labels == labels[i]) & (torch.arange(n, device=labels.device) != i)
        diff_mask = labels != labels[i]

        pos_indices = torch.where(same_mask)[0]
        neg_indices = torch.where(diff_mask)[0]
        if len(pos_indices) == 0 or len(neg_indices) == 0:
            continue

        neg_dists = dist_mat[i, neg_indices]

        if strategy == "hard":
            # Hardest positive & hardest negative
            pos_idx = pos_indices[torch.argmax(dist_mat[i, pos_indices])]
            neg_idx = neg_indices[torch.argmin(neg_dists)]
            anchors.append(i)
            positives.append(int(pos_idx))
            negatives.append(int(neg_idx))
        else:
            for pos_idx in pos_indices:
                d_ap = dist_mat[i, pos_idx]
                if strategy == "semi-hard":
                    semi_mask = (neg_dists > d_ap) & (neg_dists < d_ap + margin)
                    if torch.any(semi_mask):
                        candidates = neg_indices[semi_mask]
                        # Pick closest semi-hard negative
                        neg_idx = candidates[torch.argmin(dist_mat[i, candidates])]
                    else:
                        farther_mask = neg_dists > d_ap
                        if torch.any(farther_mask):
                            candidates = neg_indices[farther_mask]
                            neg_idx = candidates[torch.argmin(dist_mat[i, candidates])]
                        else:
                            neg_idx = neg_indices[torch.argmin(neg_dists)]
                else:  # "easy"
                    easy_mask = neg_dists >= d_ap + margin
                    if torch.any(easy_mask):
                        candidates = neg_indices[easy_mask]
                        neg_idx = candidates[0]
                    else:
                        neg_idx = neg_indices[torch.argmax(neg_dists)]

                anchors.append(i)
                positives.append(int(pos_idx))
                negatives.append(int(neg_idx))

    if len(anchors) == 0:
        raise RuntimeError("No valid triplets could be mined from the current batch.")

    return (
        embeddings[anchors],
        embeddings[positives],
        embeddings[negatives],
    )
