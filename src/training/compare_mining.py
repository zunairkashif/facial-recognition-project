"""Experimental comparison of Easy, Semi-Hard, and Hard triplet mining strategies."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import ModelConfig, OUTPUTS_DIR, PLOTS_DIR
from src.training.train import train_model


def compare_mining_strategies(epochs: int = 5, batches_per_epoch: int = 40) -> dict:
    """Train identical models with easy, semi-hard, and hard mining and compare results."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    strategies = ["easy", "semi-hard", "hard"]
    results = {}

    for strat in strategies:
        print(f"\n=== Mining Strategy: {strat.upper()} ===")
        cfg = ModelConfig(
            epochs=epochs,
            mining_strategy=strat,
            margin=0.5,
            learning_rate=1e-3,
        )
        res = train_model(
            cfg,
            save_artifacts=False,
            num_batches_per_epoch=batches_per_epoch,
            val_triplets=400,
        )
        results[strat] = res

    with open(OUTPUTS_DIR / "mining_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"easy": "#94a3b8", "semi-hard": "#2563eb", "hard": "#ef4444"}
    ep_axis = list(range(1, epochs + 1))

    for strat in strategies:
        hist = results[strat]["history"]
        axes[0].plot(ep_axis, hist["val_loss"], marker="o", label=strat, color=colors[strat])
        axes[1].plot(ep_axis, hist["val_auc"], marker="o", label=strat, color=colors[strat])

    axes[0].set_title("Validation Loss by Mining Strategy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Triplet Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("Validation ROC-AUC by Mining Strategy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val ROC-AUC")
    axes[1].set_ylim(0.4, 1.0)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "mining_strategy_comparison.png", dpi=150)
    plt.close(fig)
    return results


if __name__ == "__main__":
    compare_mining_strategies()
