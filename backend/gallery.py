"""Persistent gallery storage and nearest-centroid face matching."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np

from src.utils.config import GALLERY_DB_DIR


class GalleryManager:
    """Manages enrolled identities, their embeddings, centroids, and disk persistence."""

    def __init__(self, db_path: Path = GALLERY_DB_DIR / "gallery.json"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.people: Dict[str, Dict] = {}
        self.load()

    def load(self) -> None:
        if self.db_path.exists():
            with open(self.db_path, "r", encoding="utf-8") as f:
                self.people = json.load(f)
        else:
            self.people = {}

    def save(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.people, f, indent=2)

    def enroll(
        self,
        name: str,
        embeddings: List[np.ndarray],
        thumbnail_b64: Optional[str] = None,
    ) -> Dict:
        """Enroll or update a person with one or more L2-normalized embeddings."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Person name cannot be empty.")
        if not embeddings:
            raise ValueError("At least one face embedding is required.")

        existing = self.people.get(clean_name)
        emb_list = existing["embeddings"] if existing else []
        for emb in embeddings:
            emb_norm = emb / (np.linalg.norm(emb) + 1e-12)
            emb_list.append(emb_norm.tolist())

        centroid = np.mean(np.array(emb_list, dtype=np.float32), axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-12)

        self.people[clean_name] = {
            "embeddings": emb_list,
            "centroid": centroid.tolist(),
            "num_samples": len(emb_list),
            "created_at": existing["created_at"]
            if existing
            else datetime.now(timezone.utc).isoformat(),
            "thumbnail": thumbnail_b64 or (existing.get("thumbnail") if existing else None),
        }
        self.save()
        return {
            "name": clean_name,
            "num_samples": len(emb_list),
            "created_at": self.people[clean_name]["created_at"],
        }

    def list_people(self) -> List[Dict]:
        """Return summary metadata for all enrolled people."""
        result = []
        for name, info in sorted(self.people.items()):
            result.append(
                {
                    "name": name,
                    "num_samples": info["num_samples"],
                    "created_at": info["created_at"],
                    "thumbnail": info.get("thumbnail"),
                }
            )
        return result

    def delete_person(self, name: str) -> bool:
        if name in self.people:
            del self.people[name]
            self.save()
            return True
        return False

    def match(self, embedding: np.ndarray, threshold: float) -> Tuple[str, float, float]:
        """Match a query embedding against enrolled centroids.

        Returns (identity_or_Unknown, min_distance, confidence_0_to_1).
        """
        if not self.people:
            return "Unknown", 2.0, 0.0

        names = list(self.people.keys())
        centroids = np.array(
            [self.people[n]["centroid"] for n in names], dtype=np.float32
        )
        q = embedding.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)

        dists = np.linalg.norm(centroids - q[None, :], axis=1)
        best_idx = int(np.argmin(dists))
        min_dist = float(dists[best_idx])

        # Smooth confidence score in [0, 1] where threshold maps to 0.50
        confidence = float(max(0.0, min(1.0, 1.0 - (min_dist / max(2.0 * threshold, 1e-6)))))

        if min_dist > threshold:
            return "Unknown", round(min_dist, 4), round(confidence, 4)
        return names[best_idx], round(min_dist, 4), round(confidence, 4)
