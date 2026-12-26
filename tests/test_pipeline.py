"""Unit and integration tests for data splits, triplets, mining, model, loss, and evaluation."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.download_lfw import create_identity_splits
from src.data.triplet_dataset import (
    LFWTripletDataset,
    validate_triplet,
    mine_batch_triplets,
    build_transforms,
)
from src.models.siamese_net import SiameseNetwork
from src.models.triplet_loss import TripletLoss
from src.evaluation.evaluate import evaluate_identification_gallery, load_saved_model
from src.utils.config import ModelConfig


def _create_dummy_lfw_df(tmp_path: Path, n_ids: int = 12, imgs_per_id: int = 4) -> pd.DataFrame:
    rows = []
    for i in range(n_ids):
        ident = f"Person_{i:02d}"
        for j in range(imgs_per_id):
            p = tmp_path / f"{ident}_{j}.jpg"
            arr = np.full((64, 64, 3), fill_value=(i * 20 + j * 5) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(p)
            rows.append({"image_path": str(p), "identity": ident, "width": 64, "height": 64})
    return pd.DataFrame(rows)


def test_identity_splits_zero_overlap(tmp_path: Path):
    df = _create_dummy_lfw_df(tmp_path, n_ids=20, imgs_per_id=3)
    train_df, val_df, test_df = create_identity_splits(df, min_images_per_identity=2)

    train_ids = set(train_df["identity"])
    val_ids = set(val_df["identity"])
    test_ids = set(test_df["identity"])

    assert len(train_ids) > 0 and len(val_ids) > 0 and len(test_ids) > 0
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_triplet_dataset_and_dataloader(tmp_path: Path):
    df = _create_dummy_lfw_df(tmp_path, n_ids=6, imgs_per_id=3)
    ds = LFWTripletDataset(df, transform=build_transforms(96, is_train=False), triplets_per_epoch=12)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    a, p, n = next(iter(loader))

    assert a.shape == (4, 3, 96, 96)
    assert p.shape == (4, 3, 96, 96)
    assert n.shape == (4, 3, 96, 96)
    assert validate_triplet("Alice", "Alice", "Bob") is True
    assert validate_triplet("Alice", "Bob", "Bob") is False
    assert validate_triplet("Alice", "Alice", "Alice") is False


def test_triplet_mining_strategies():
    torch.manual_seed(0)
    embeddings = torch.nn.functional.normalize(torch.randn(16, 128), p=2, dim=1)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])

    for strategy in ("easy", "semi-hard", "hard"):
        a, p, n = mine_batch_triplets(embeddings, labels, margin=0.5, strategy=strategy)
        assert a.shape == p.shape == n.shape
        assert a.shape[1] == 128
        assert a.shape[0] > 0


def test_siamese_embedding_normalization_and_shared_weights():
    model = SiameseNetwork(embedding_dim=128)
    model.eval()
    x1 = torch.randn(2, 3, 96, 96)
    x2 = x1.clone()
    x3 = torch.randn(2, 3, 96, 96)

    e1, e2, e3 = model(x1, x2, x3)
    assert e1.shape == (2, 128)
    norms = torch.norm(e1, p=2, dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)
    # Shared weights guarantee identical inputs produce identical embeddings
    assert torch.allclose(e1, e2, atol=1e-6)


def test_triplet_loss_behavior():
    loss_fn = TripletLoss(margin=0.5)
    a = torch.tensor([[1.0, 0.0]])
    p = torch.tensor([[1.0, 0.0]])  # d(a, p) = 0
    n_far = torch.tensor([[0.0, 1.0]])  # d(a, n) = sqrt(2) > 0.5
    n_close = torch.tensor([[0.99, 0.1]])  # d(a, n) < 0.5

    assert torch.isclose(loss_fn(a, p, n_far), torch.tensor(0.0), atol=1e-6)
    assert loss_fn(a, p, n_close).item() > 0.0


def test_model_save_and_load(tmp_path: Path):
    cfg = ModelConfig(embedding_dim=64, image_size=96, distance_threshold=0.65)
    cfg_path = tmp_path / "model_config.json"
    weights_path = tmp_path / "siamese_best.pth"

    model = SiameseNetwork(embedding_dim=64, dropout=0.0)
    model.eval()
    torch.save(model.state_dict(), weights_path)
    cfg.save(cfg_path)

    loaded_model, loaded_cfg = load_saved_model(weights_path=weights_path, config_path=cfg_path)
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        assert torch.allclose(model.encode(x), loaded_model.encode(x), atol=1e-6)
    assert loaded_cfg.distance_threshold == 0.65


def test_identification_and_unknown_detection():
    # Create 4 well-separated unit vectors for 4 identities (3 known + 1 unknown)
    identities = ["A"] * 4 + ["B"] * 4 + ["C"] * 4 + ["Impostor"] * 3
    vecs = []
    for base in [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    ]:
        for _ in range(4):
            vecs.append(base)
    for _ in range(3):
        vecs.append([0, 0, 0, 1])
    embs = np.array(vecs, dtype=np.float32)

    res = evaluate_identification_gallery(embs, identities, threshold=0.5, seed=42)
    assert res["known_identification_accuracy"] == 1.0
    assert res["unknown_rejection_accuracy"] == 1.0
