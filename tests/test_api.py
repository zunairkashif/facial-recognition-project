"""API integration tests for FastAPI backend endpoints."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import app, state
from backend.gallery import GalleryManager
from src.utils.config import PROCESSED_DATA_DIR


def _get_sample_face_image_bytes() -> bytes:
    """Load a real LFW face image if available; otherwise generate a fallback image."""
    meta_path = PROCESSED_DATA_DIR / "lfw_metadata.csv"
    if meta_path.exists():
        df = pd.read_csv(meta_path)
        for p in df["image_path"].head(20):
            if Path(p).exists():
                return Path(p).read_bytes()
    # Fallback synthetic image
    img = np.zeros((160, 160, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(app) as c:
        # Isolate gallery DB for tests so we don't mutate user's gallery
        state.gallery = GalleryManager(db_path=tmp_path / "test_gallery.json")
        yield c


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_image_recognition_and_error_handling(client: TestClient):
    # Empty / corrupted upload -> 400
    bad = client.post("/api/recognize/image", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert bad.status_code == 400

    # Valid image
    img_bytes = _get_sample_face_image_bytes()
    resp = client.post("/api/recognize/image", files={"file": ("face.jpg", img_bytes, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert "faces" in data
    assert "latency_ms" in data
    assert "fps" in data


def test_gallery_enroll_list_delete_and_match(client: TestClient):
    img_bytes = _get_sample_face_image_bytes()
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if not state.detector.detect_faces(bgr):
        pytest.skip("Sample image did not trigger Haar face detector.")

    # Enroll person
    enroll_resp = client.post(
        "/api/gallery/enroll",
        data={"name": "Test Person"},
        files=[("files", ("face.jpg", img_bytes, "image/jpeg"))],
    )
    assert enroll_resp.status_code == 200
    assert enroll_resp.json()["person"]["name"] == "Test Person"

    # List gallery
    list_resp = client.get("/api/gallery")
    assert list_resp.status_code == 200
    names = [p["name"] for p in list_resp.json()["people"]]
    assert "Test Person" in names

    # Recognize same image -> should match Test Person
    rec_resp = client.post("/api/recognize/image", files={"file": ("face.jpg", img_bytes, "image/jpeg")})
    assert rec_resp.status_code == 200
    faces = rec_resp.json()["faces"]
    assert len(faces) >= 1
    assert faces[0]["name"] == "Test Person"

    # Delete person
    del_resp = client.delete("/api/gallery/Test Person")
    assert del_resp.status_code == 200
    assert client.get("/api/gallery").json()["people"] == []


def test_webcam_frame_skip_and_video_endpoint(client: TestClient, tmp_path: Path):
    img_bytes = _get_sample_face_image_bytes()
    # Frame 0 -> processed=True, Frame 1 -> processed=False (frame_skip=3)
    r0 = client.post(
        "/api/recognize/frame",
        data={"frame_index": 0, "frame_skip": 3, "session_id": "test_cam"},
        files={"file": ("f0.jpg", img_bytes, "image/jpeg")},
    )
    r1 = client.post(
        "/api/recognize/frame",
        data={"frame_index": 1, "frame_skip": 3, "session_id": "test_cam"},
        files={"file": ("f1.jpg", img_bytes, "image/jpeg")},
    )
    assert r0.status_code == 200 and r0.json()["processed"] is True
    assert r1.status_code == 200 and r1.json()["processed"] is False

    # Create a tiny 6-frame MP4 video
    vid_path = tmp_path / "test_vid.mp4"
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for _ in range(6):
        writer.write(frame)
    writer.release()

    vid_resp = client.post(
        "/api/recognize/video",
        data={"frame_skip": 2},
        files={"file": ("test_vid.mp4", vid_path.read_bytes(), "video/mp4")},
    )
    assert vid_resp.status_code == 200
    vdata = vid_resp.json()
    assert vdata["total_frames"] == 6
    assert vdata["processed_frames"] == 3
    assert len(vdata["timeline"]) == 6
