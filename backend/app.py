"""FastAPI backend serving the Siamese facial recognition model and web frontend."""

import base64
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.gallery import GalleryManager
from src.data.face_detector import FaceDetector
from src.models.siamese_net import SiameseNetwork
from src.utils.config import ModelConfig, PROJECT_ROOT, SAVED_MODELS_DIR

FRONTEND_DIR = PROJECT_ROOT / "frontend"


class AppState:
    model: Optional[SiameseNetwork] = None
    config: Optional[ModelConfig] = None
    detector: Optional[FaceDetector] = None
    gallery: Optional[GalleryManager] = None
    device: torch.device = torch.device("cpu")
    frame_cache: Dict[str, List[Dict]] = {}


state = AppState()


def load_model_into_state() -> None:
    """Load saved model weights, config, detector, and gallery once at startup."""
    weights_path = SAVED_MODELS_DIR / "siamese_best.pth"
    config_path = SAVED_MODELS_DIR / "model_config.json"

    state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config_path.exists():
        state.config = ModelConfig.load(config_path)
    else:
        state.config = ModelConfig()

    model = SiameseNetwork(embedding_dim=state.config.embedding_dim, dropout=0.0)
    if weights_path.exists():
        weights = torch.load(weights_path, map_location=state.device, weights_only=True)
        model.load_state_dict(weights)
    model.to(state.device)
    model.eval()

    state.model = model
    state.detector = FaceDetector(image_size=state.config.image_size)
    state.gallery = GalleryManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_into_state()
    yield


app = FastAPI(
    title="End-to-End Facial Recognition API",
    description="FastAPI backend for custom PyTorch Siamese Network trained on LFW.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    return img


@torch.no_grad()
def _recognize_bgr(bgr_image: np.ndarray, threshold: Optional[float] = None) -> List[Dict]:
    if state.model is None or state.detector is None or state.gallery is None or state.config is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    thresh = threshold if threshold is not None else state.config.distance_threshold
    detections = state.detector.detect_and_preprocess(bgr_image)
    if not detections:
        return []

    batch = torch.stack([d["tensor"] for d in detections]).to(state.device)
    embeddings = state.model.encode(batch).cpu().numpy()

    results: List[Dict] = []
    for det, emb in zip(detections, embeddings):
        name, dist, conf = state.gallery.match(emb, threshold=thresh)
        x, y, w, h = det["box"]
        results.append(
            {
                "box": [int(x), int(y), int(w), int(h)],
                "name": name,
                "distance": dist,
                "confidence": conf,
                "glasses": bool(det["glasses"]),
            }
        )
    return results


def _smooth_faces(prev_faces: List[Dict], new_faces: List[Dict], alpha: float = 0.65) -> List[Dict]:
    """Smooth bounding boxes between processed frames when face counts match."""
    if not prev_faces or len(prev_faces) != len(new_faces):
        return new_faces
    smoothed = []
    for pf, nf in zip(prev_faces, new_faces):
        px, py, pw, ph = pf["box"]
        nx, ny, nw, nh = nf["box"]
        box = [
            int(round(alpha * nx + (1 - alpha) * px)),
            int(round(alpha * ny + (1 - alpha) * py)),
            int(round(alpha * nw + (1 - alpha) * pw)),
            int(round(alpha * nh + (1 - alpha) * ph)),
        ]
        smoothed.append({**nf, "box": box})
    return smoothed


@app.get("/api/health")
def health_check():
    if state.model is None:
        load_model_into_state()
    return {
        "status": "ok",
        "model_loaded": state.model is not None,
        "weights_present": (SAVED_MODELS_DIR / "siamese_best.pth").exists(),
        "threshold": state.config.distance_threshold if state.config else None,
        "gallery_count": len(state.gallery.people) if state.gallery else 0,
        "device": str(state.device),
    }


@app.post("/api/config/threshold")
def update_threshold(threshold: float = Form(...)):
    if not (0.1 <= threshold <= 2.0):
        raise HTTPException(status_code=400, detail="Threshold must be between 0.1 and 2.0.")
    if state.config is None:
        raise HTTPException(status_code=503, detail="Config not loaded.")
    state.config.distance_threshold = round(float(threshold), 4)
    return {"threshold": state.config.distance_threshold}


@app.post("/api/recognize/image")
async def recognize_image(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    t0 = time.perf_counter()
    img = _decode_image_bytes(raw)
    faces = _recognize_bgr(img, threshold=threshold)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0

    h, w = img.shape[:2]
    return {
        "faces": faces,
        "image_width": int(w),
        "image_height": int(h),
        "latency_ms": round(elapsed_ms, 2),
        "fps": round(fps, 2),
        "message": None if faces else "No face detected in the uploaded image.",
    }


@app.post("/api/recognize/frame")
async def recognize_frame(
    file: UploadFile = File(...),
    frame_index: int = Form(0),
    frame_skip: int = Form(3),
    session_id: str = Form("webcam"),
    threshold: Optional[float] = Form(None),
):
    if frame_skip < 1 or frame_skip > 10:
        raise HTTPException(status_code=400, detail="frame_skip must be between 1 and 10.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty frame payload.")

    t0 = time.perf_counter()
    img = _decode_image_bytes(raw)
    h, w = img.shape[:2]

    should_process = (frame_index % frame_skip == 0) or (session_id not in state.frame_cache)
    if should_process:
        raw_faces = _recognize_bgr(img, threshold=threshold)
        prev = state.frame_cache.get(session_id, [])
        faces = _smooth_faces(prev, raw_faces)
        state.frame_cache[session_id] = faces
    else:
        faces = state.frame_cache.get(session_id, [])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0

    return {
        "faces": faces,
        "processed": should_process,
        "frame_index": frame_index,
        "frame_skip": frame_skip,
        "image_width": int(w),
        "image_height": int(h),
        "latency_ms": round(elapsed_ms, 2),
        "fps": round(fps, 2),
    }


@app.post("/api/recognize/video")
async def recognize_video(
    file: UploadFile = File(...),
    frame_skip: int = Form(3),
    threshold: Optional[float] = Form(None),
):
    if frame_skip < 1 or frame_skip > 10:
        raise HTTPException(status_code=400, detail="frame_skip must be between 1 and 10.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open uploaded video file.")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        timeline: List[Dict] = []
        last_faces: List[Dict] = []
        total_frames = 0
        processed_frames = 0
        identities_seen = set()

        t_start = time.perf_counter()
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if total_frames % frame_skip == 0:
                raw_faces = _recognize_bgr(frame, threshold=threshold)
                last_faces = _smooth_faces(last_faces, raw_faces)
                processed_frames += 1
                for f in last_faces:
                    identities_seen.add(f["name"])

            timeline.append(
                {
                    "frame": total_frames,
                    "time_sec": round(total_frames / video_fps, 3),
                    "faces": last_faces,
                }
            )
            total_frames += 1

        cap.release()
        total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        proc_fps = (total_frames / (total_elapsed_ms / 1000.0)) if total_elapsed_ms > 0 else 0.0

        return {
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "frame_skip": frame_skip,
            "video_fps": round(video_fps, 2),
            "processing_fps": round(proc_fps, 2),
            "latency_ms": round(total_elapsed_ms, 2),
            "image_width": width,
            "image_height": height,
            "identities_seen": sorted(identities_seen),
            "timeline": timeline,
        }
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/gallery/enroll")
async def enroll_person(
    name: str = Form(...),
    files: List[UploadFile] = File(...),
):
    if state.model is None or state.detector is None or state.gallery is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Person name cannot be empty.")

    embeddings: List[np.ndarray] = []
    thumbnail_b64: Optional[str] = None

    for upload in files:
        raw = await upload.read()
        if not raw:
            continue
        img = _decode_image_bytes(raw)
        detections = state.detector.detect_and_preprocess(img)
        if not detections:
            raise HTTPException(
                status_code=400,
                detail=f"No face detected in uploaded image '{upload.filename}'. Please use a clear frontal photo.",
            )

        primary = detections[0]
        with torch.no_grad():
            emb = state.model.encode(primary["tensor"].unsqueeze(0).to(state.device)).cpu().numpy()[0]
        embeddings.append(emb)

        if thumbnail_b64 is None:
            crop = state.detector.crop_face(img, primary["box"])
            thumb = cv2.resize(crop, (128, 128))
            ok, buf = cv2.imencode(".jpg", thumb)
            if ok:
                thumbnail_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    if not embeddings:
        raise HTTPException(status_code=400, detail="No valid face images provided.")

    record = state.gallery.enroll(clean_name, embeddings, thumbnail_b64=thumbnail_b64)
    return {"status": "enrolled", "person": record}


@app.get("/api/gallery")
def list_gallery():
    if state.gallery is None:
        raise HTTPException(status_code=503, detail="Gallery not initialized.")
    return {"people": state.gallery.list_people()}


@app.delete("/api/gallery/{name}")
def delete_gallery_person(name: str):
    if state.gallery is None:
        raise HTTPException(status_code=503, detail="Gallery not initialized.")
    deleted = state.gallery.delete_person(name)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Person '{name}' not found in gallery.")
    return {"status": "deleted", "name": name}


if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
    if (FRONTEND_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return {"message": "FastAPI Facial Recognition Backend is running."}
    return FileResponse(str(index_path))
