"""Standalone evaluation script for verification, identification, and visualization.

Loads the saved Siamese model weights and config independently without any training code.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from torch.utils.data import DataLoader
from torchvision import transforms

from src.utils.config import (
    ModelConfig,
    PROCESSED_DATA_DIR,
    SAVED_MODELS_DIR,
    PLOTS_DIR,
    OUTPUTS_DIR,
)
from src.data.triplet_dataset import LFWImageDataset, build_transforms
from src.models.siamese_net import SiameseNetwork


def load_saved_model(
    weights_path: Path = SAVED_MODELS_DIR / "siamese_best.pth",
    config_path: Path = SAVED_MODELS_DIR / "model_config.json",
    device: torch.device = torch.device("cpu"),
) -> Tuple[SiameseNetwork, ModelConfig]:
    """Load trained SiameseNetwork and its ModelConfig from disk."""
    config = ModelConfig.load(config_path)
    model = SiameseNetwork(embedding_dim=config.embedding_dim, dropout=0.0)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, config


@torch.no_grad()
def extract_embeddings(
    model: SiameseNetwork,
    df: pd.DataFrame,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Compute L2-normalized embeddings for all rows in df."""
    ds = LFWImageDataset(df, transform=build_transforms(image_size, is_train=False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    embs, ids, paths = [], [], []
    for imgs, _, batch_ids, batch_paths in loader:
        imgs = imgs.to(device)
        out = model.encode(imgs).cpu().numpy()
        embs.append(out)
        ids.extend(list(batch_ids))
        paths.extend(list(batch_paths))

    return np.vstack(embs), ids, paths


def build_verification_pairs(
    embeddings: np.ndarray,
    identities: List[str],
    paths: List[str],
    max_pairs_per_class: int = 600,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, str, int, float]]]:
    """Generate balanced same-person (1) and different-person (0) pairs from test embeddings."""
    rng = np.random.default_rng(seed)
    id_to_idxs: Dict[str, List[int]] = {}
    for idx, ident in enumerate(identities):
        id_to_idxs.setdefault(ident, []).append(idx)

    multi_ids = [k for k, v in id_to_idxs.items() if len(v) >= 2]
    same_pairs, diff_pairs = [], []

    # Same-person pairs
    for ident in multi_ids:
        idxs = id_to_idxs[ident]
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                same_pairs.append((idxs[i], idxs[j]))
    rng.shuffle(same_pairs)
    same_pairs = same_pairs[:max_pairs_per_class]

    # Different-person pairs
    all_ids = list(id_to_idxs.keys())
    while len(diff_pairs) < len(same_pairs):
        id1, id2 = rng.choice(all_ids, size=2, replace=False)
        i = int(rng.choice(id_to_idxs[id1]))
        j = int(rng.choice(id_to_idxs[id2]))
        diff_pairs.append((i, j))

    y_true, distances, pair_records = [], [], []
    for label, pairs in [(1, same_pairs), (0, diff_pairs)]:
        for i, j in pairs:
            d = float(np.linalg.norm(embeddings[i] - embeddings[j]))
            y_true.append(label)
            distances.append(d)
            pair_records.append((paths[i], paths[j], label, d))

    return np.array(y_true), np.array(distances), pair_records


def evaluate_identification_gallery(
    embeddings: np.ndarray,
    identities: List[str],
    threshold: float,
    seed: int = 42,
) -> Dict:
    """Evaluate closed-set + open-set (Unknown) identification using class centroids.

    Splits test identities into:
      - Enrolled gallery identities (>= 3 images): 2 images enrolled as class centroid,
        remaining images used as known queries.
      - Unenrolled impostor identities: all images used as unknown queries (must return 'Unknown').
    """
    rng = np.random.default_rng(seed)
    id_to_idxs: Dict[str, List[int]] = {}
    for idx, ident in enumerate(identities):
        id_to_idxs.setdefault(ident, []).append(idx)

    enrollable = [k for k, v in id_to_idxs.items() if len(v) >= 3]
    rng.shuffle(enrollable)
    split_point = max(1, int(len(enrollable) * 0.75))
    known_ids = set(enrollable[:split_point])

    gallery_centroids: Dict[str, np.ndarray] = {}
    known_queries: List[Tuple[np.ndarray, str]] = []
    unknown_queries: List[Tuple[np.ndarray, str]] = []

    for ident, idxs in id_to_idxs.items():
        if ident in known_ids:
            enroll_idxs = idxs[:2]
            query_idxs = idxs[2:]
            centroid = embeddings[enroll_idxs].mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
            gallery_centroids[ident] = centroid
            for qi in query_idxs:
                known_queries.append((embeddings[qi], ident))
        else:
            for qi in idxs:
                unknown_queries.append((embeddings[qi], "Unknown"))

    gallery_names = list(gallery_centroids.keys())
    gallery_matrix = np.stack([gallery_centroids[n] for n in gallery_names], axis=0)

    def predict(emb: np.ndarray) -> Tuple[str, float]:
        dists = np.linalg.norm(gallery_matrix - emb[None, :], axis=1)
        best_i = int(np.argmin(dists))
        min_dist = float(dists[best_i])
        if min_dist > threshold:
            return "Unknown", min_dist
        return gallery_names[best_i], min_dist

    known_correct = 0
    for emb, true_id in known_queries:
        pred_id, _ = predict(emb)
        if pred_id == true_id:
            known_correct += 1

    unknown_correct = 0
    for emb, _ in unknown_queries:
        pred_id, _ = predict(emb)
        if pred_id == "Unknown":
            unknown_correct += 1

    known_acc = known_correct / max(1, len(known_queries))
    unknown_acc = unknown_correct / max(1, len(unknown_queries))
    overall_acc = (known_correct + unknown_correct) / max(1, len(known_queries) + len(unknown_queries))

    return {
        "gallery_identities": len(gallery_names),
        "known_queries": len(known_queries),
        "unknown_queries": len(unknown_queries),
        "known_identification_accuracy": round(known_acc, 4),
        "unknown_rejection_accuracy": round(unknown_acc, 4),
        "overall_open_set_accuracy": round(overall_acc, 4),
    }


def plot_roc_and_histograms(
    y_true: np.ndarray,
    distances: np.ndarray,
    threshold: float,
    auc: float,
) -> None:
    """Save ROC curve and same/different distance histogram plots."""
    fpr, tpr, _ = roc_curve(y_true, -distances)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, color="#2563eb", lw=2, label=f"Siamese Net (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", label="Random")
    ax.set_title("Face Verification ROC Curve (Unseen Test Identities)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "test_roc_curve.png", dpi=150)
    plt.close(fig)

    same_dists = distances[y_true == 1]
    diff_dists = distances[y_true == 0]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.hist(same_dists, bins=35, alpha=0.65, color="#10b981", label="Same Person", density=True)
    ax.hist(diff_dists, bins=35, alpha=0.65, color="#ef4444", label="Different Person", density=True)
    ax.axvline(threshold, color="#1e293b", linestyle="--", lw=2, label=f"Threshold = {threshold:.3f}")
    ax.set_title("Pairwise Embedding Distance Distribution (Test Set)")
    ax.set_xlabel("Euclidean Distance")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "test_distance_histogram.png", dpi=150)
    plt.close(fig)


def plot_embeddings_2d(embeddings: np.ndarray, identities: List[str], top_k: int = 8) -> None:
    """Visualize top_k test identities using PCA and t-SNE."""
    counts = pd.Series(identities).value_counts()
    chosen_ids = counts.head(top_k).index.tolist()
    mask = np.isin(identities, chosen_ids)
    sub_emb = embeddings[mask]
    sub_ids = np.array(identities)[mask]

    pca_2d = PCA(n_components=2, random_state=42).fit_transform(sub_emb)
    perplexity = min(15, max(5, len(sub_emb) // 4))
    tsne_2d = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(sub_emb)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    cmap = plt.get_cmap("tab10")
    for idx, ident in enumerate(chosen_ids):
        pts_mask = sub_ids == ident
        label = ident.replace("_", " ")
        axes[0].scatter(pca_2d[pts_mask, 0], pca_2d[pts_mask, 1], color=cmap(idx), label=label, s=28, alpha=0.8)
        axes[1].scatter(tsne_2d[pts_mask, 0], tsne_2d[pts_mask, 1], color=cmap(idx), label=label, s=28, alpha=0.8)

    axes[0].set_title("PCA Embedding Projection (Unseen Test Identities)")
    axes[1].set_title("t-SNE Embedding Projection (Unseen Test Identities)")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "test_embedding_pca_tsne.png", dpi=150)
    plt.close(fig)


def plot_prediction_examples(
    pair_records: List[Tuple[str, str, int, float]],
    threshold: float,
) -> None:
    """Plot 2 correct and 2 incorrect verification pair examples."""
    correct, incorrect = [], []
    for p1, p2, true_lbl, dist in pair_records:
        pred_lbl = 1 if dist <= threshold else 0
        if pred_lbl == true_lbl and len(correct) < 2:
            correct.append((p1, p2, true_lbl, pred_lbl, dist))
        elif pred_lbl != true_lbl and len(incorrect) < 2:
            incorrect.append((p1, p2, true_lbl, pred_lbl, dist))
        if len(correct) == 2 and len(incorrect) == 2:
            break

    examples = correct + incorrect
    if not examples:
        return

    fig, axes = plt.subplots(len(examples), 2, figsize=(6.5, 2.8 * len(examples)))
    if len(examples) == 1:
        axes = np.array([axes])

    for row_idx, (p1, p2, true_lbl, pred_lbl, dist) in enumerate(examples):
        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")
        status = "CORRECT" if true_lbl == pred_lbl else "INCORRECT"
        axes[row_idx, 0].imshow(img1)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 0].set_title(f"{status} | True: {'Same' if true_lbl else 'Diff'}", fontsize=9)
        axes[row_idx, 1].imshow(img2)
        axes[row_idx, 1].axis("off")
        axes[row_idx, 1].set_title(f"Pred: {'Same' if pred_lbl else 'Diff'} (d={dist:.3f})", fontsize=9)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "test_prediction_examples.png", dpi=150)
    plt.close(fig)


def run_evaluation() -> Dict:
    """Run complete standalone evaluation on unseen test_split.csv."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_saved_model(device=device)
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_split.csv")

    embeddings, identities, paths = extract_embeddings(
        model, test_df, image_size=config.image_size, device=device
    )

    y_true, distances, pair_records = build_verification_pairs(embeddings, identities, paths)
    auc = float(roc_auc_score(y_true, -distances))
    threshold = config.distance_threshold
    y_pred = (distances <= threshold).astype(int)
    acc = float(accuracy_score(y_true, y_pred))

    id_results = evaluate_identification_gallery(embeddings, identities, threshold=threshold)

    plot_roc_and_histograms(y_true, distances, threshold, auc)
    plot_embeddings_2d(embeddings, identities)
    plot_prediction_examples(pair_records, threshold)

    results = {
        "test_images": int(len(test_df)),
        "test_identities": int(test_df["identity"].nunique()),
        "verification_pairs": int(len(y_true)),
        "distance_threshold": float(threshold),
        "verification_accuracy": round(acc, 4),
        "verification_roc_auc": round(auc, 4),
        "identification": id_results,
    }

    with open(OUTPUTS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    res = run_evaluation()
    print(json.dumps(res, indent=2))
