"""Training pipeline for the custom Siamese Neural Network with Triplet Loss."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

from src.utils.config import (
    ModelConfig,
    PROCESSED_DATA_DIR,
    SAVED_MODELS_DIR,
    PLOTS_DIR,
    OUTPUTS_DIR,
)
from src.data.triplet_dataset import (
    LFWImageDataset,
    LFWTripletDataset,
    PKBatchSampler,
    build_transforms,
    mine_batch_triplets,
)
from src.models.siamese_net import SiameseNetwork
from src.models.triplet_loss import TripletLoss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_validation(
    model: SiameseNetwork,
    val_triplet_loader: DataLoader,
    criterion: TripletLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Compute validation triplet loss, ROC-AUC, best accuracy, and optimal threshold."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    pos_dists: List[float] = []
    neg_dists: List[float] = []

    for anchor, positive, negative in val_triplet_loader:
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        emb_a, emb_p, emb_n = model(anchor, positive, negative)
        loss = criterion(emb_a, emb_p, emb_n)
        total_loss += float(loss.item())
        n_batches += 1

        d_ap = torch.norm(emb_a - emb_p, p=2, dim=1).cpu().numpy()
        d_an = torch.norm(emb_a - emb_n, p=2, dim=1).cpu().numpy()
        pos_dists.extend(d_ap.tolist())
        neg_dists.extend(d_an.tolist())

    y_true = np.array([1] * len(pos_dists) + [0] * len(neg_dists))
    distances = np.array(pos_dists + neg_dists)
    # Higher score = more likely same person => -distance
    scores = -distances

    auc = float(roc_auc_score(y_true, scores))
    fpr, tpr, thresholds_neg = roc_curve(y_true, scores)
    # Youden's J statistic to pick threshold
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    best_threshold = float(-thresholds_neg[best_idx])

    preds = (distances <= best_threshold).astype(int)
    best_acc = float((preds == y_true).mean())

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_auc": auc,
        "val_acc": best_acc,
        "val_threshold": best_threshold,
        "val_pos_dist": float(np.mean(pos_dists)),
        "val_neg_dist": float(np.mean(neg_dists)),
    }


def train_model(
    config: ModelConfig,
    save_artifacts: bool = True,
    num_batches_per_epoch: int = 80,
    val_triplets: int = 600,
) -> Dict:
    """Train SiameseNetwork on LFW train_split and validate on val_split."""
    set_seed(config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val_split.csv")

    train_ds = LFWImageDataset(
        train_df, transform=build_transforms(config.image_size, is_train=True)
    )
    pk_sampler = PKBatchSampler(
        train_ds.labels,
        p_identities=16,
        k_samples=4,
        num_batches=num_batches_per_epoch,
        seed=config.random_seed,
    )
    train_loader = DataLoader(train_ds, batch_sampler=pk_sampler, num_workers=0)

    val_triplet_ds = LFWTripletDataset(
        val_df,
        transform=build_transforms(config.image_size, is_train=False),
        triplets_per_epoch=val_triplets,
        seed=config.random_seed + 1,
    )
    val_loader = DataLoader(
        val_triplet_ds, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    model = SiameseNetwork(embedding_dim=config.embedding_dim).to(device)
    criterion = TripletLoss(margin=config.margin)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs)
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
        "val_acc": [],
        "val_pos_dist": [],
        "val_neg_dist": [],
    }

    best_val_auc = -1.0
    best_threshold = config.distance_threshold
    best_state = None

    start_time = time.time()
    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for images, labels, _, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            embeddings = model.encode(images)
            emb_a, emb_p, emb_n = mine_batch_triplets(
                embeddings, labels, margin=config.margin, strategy=config.mining_strategy
            )
            loss = criterion(emb_a, emb_p, emb_n)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)
        val_metrics = evaluate_validation(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["val_loss"])
        history["val_auc"].append(val_metrics["val_auc"])
        history["val_acc"].append(val_metrics["val_acc"])
        history["val_pos_dist"].append(val_metrics["val_pos_dist"])
        history["val_neg_dist"].append(val_metrics["val_neg_dist"])

        print(
            f"[Epoch {epoch:02d}/{config.epochs:02d}] "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"val_auc={val_metrics['val_auc']:.4f} | val_acc={val_metrics['val_acc']:.4f}"
        )

        if val_metrics["val_auc"] > best_val_auc:
            best_val_auc = val_metrics["val_auc"]
            best_threshold = val_metrics["val_threshold"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - start_time
    config.distance_threshold = round(best_threshold, 4)

    if save_artifacts and best_state is not None:
        SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)

        torch.save(best_state, SAVED_MODELS_DIR / "siamese_best.pth")
        config.save(SAVED_MODELS_DIR / "model_config.json")

        with open(OUTPUTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        plot_training_curves(history, PLOTS_DIR / "training_curves.png")

    return {
        "history": history,
        "best_val_auc": best_val_auc,
        "best_threshold": config.distance_threshold,
        "elapsed_seconds": round(elapsed, 2),
    }


def plot_training_curves(history: Dict[str, List[float]], output_path: Path) -> None:
    """Plot training/validation loss and validation ROC-AUC & accuracy."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#2563eb")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss", color="#ef4444")
    axes[0].set_title("Training vs Validation Triplet Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Triplet Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, history["val_auc"], marker="o", label="Val ROC-AUC", color="#10b981")
    axes[1].plot(epochs, history["val_acc"], marker="s", label="Val Accuracy", color="#f59e0b")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Siamese Network on LFW")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batches", type=int, default=80)
    parser.add_argument("--strategy", type=str, default="semi-hard", choices=["easy", "semi-hard", "hard"])
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    cfg = ModelConfig(
        epochs=args.epochs,
        mining_strategy=args.strategy,
        margin=args.margin,
        learning_rate=args.lr,
    )
    result = train_model(cfg, save_artifacts=True, num_batches_per_epoch=args.batches)
    print(f"Training finished in {result['elapsed_seconds']}s | Best Val AUC: {result['best_val_auc']:.4f} | Threshold: {result['best_threshold']}")


if __name__ == "__main__":
    main()
