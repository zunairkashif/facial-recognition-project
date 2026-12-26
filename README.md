# End-to-End Facial Recognition System on LFW

An end-to-end facial recognition system built from scratch using a custom **PyTorch Siamese Neural Network** trained with **Triplet Loss** on the **LFW (Labeled Faces in the Wild)** dataset, served through a **FastAPI** backend and an interactive **HTML / Bootstrap / jQuery** web dashboard.

> **No pretrained facial recognition weights or libraries** (such as FaceNet, `facenet-pytorch`, DeepFace, `face_recognition`, or InsightFace) are used. OpenCV Haar Cascades are used strictly for face detection/cropping and optional glasses detection.

---

## Objectives
1. Download and explore the LFW dataset (identity distribution, class imbalance, image dimensions) and create **zero-overlap** train/validation/test identity splits.
2. Implement a custom PyTorch `Dataset` and `DataLoader` for anchor-positive-negative triplets, and experimentally compare **easy**, **semi-hard**, and **hard** triplet mining.
3. Design and train a custom CNN Siamese embedding network with shared weights, L2-normalized 128-D embeddings, and custom Triplet Loss (`margin = 0.5`).
4. Evaluate the saved model independently (without training code) on unseen test identities for **verification** (accuracy, ROC curve, AUC, distance threshold) and **open-set identification** (class-centroid nearest-neighbor matching with `"Unknown"` rejection), plus PCA/t-SNE and distance histograms.
5. Serve the model via a **FastAPI** backend supporting image, video, and live webcam recognition (with configurable frame-skipping of 2–4 frames and bounding-box smoothing), plus persistent person enrolment and gallery management.
6. Provide a clean, responsive web frontend using HTML, CSS, JavaScript, jQuery, and Bootstrap 5.

---

## Technologies
- **Deep Learning**: PyTorch, Torchvision
- **Computer Vision**: OpenCV (`cv2`), Pillow
- **Data & Evaluation**: NumPy, Pandas, Scikit-learn, Matplotlib
- **Backend**: FastAPI, Uvicorn, Python-Multipart
- **Frontend**: HTML5, CSS3, JavaScript, jQuery 3.7, Bootstrap 5.3
- **Testing**: Pytest, HTTPX

---

## Architecture

1. **Face Detection & Preprocessing (`src/data/face_detector.py`)**:
   - Detects faces using `haarcascade_frontalface_default.xml`, crops with 20% padding, resizes to `96x96`, and normalizes RGB tensors to `[-1, 1]`.
   - Includes optional glasses detection using `haarcascade_eye_tree_eyeglasses.xml`.
2. **Custom Siamese Embedding Network (`src/models/siamese_net.py`)**:
   - 4 residual convolutional stages (`3 -> 32 -> 64 -> 128 -> 256`) with `BatchNorm2d`, `ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Dropout(0.2)`, `Linear(256, 128)`, and L2 normalization (`||e||_2 = 1`).
   - **Why 128-D & Margin 0.5?** On the unit hypersphere (`[0, 2]` Euclidean distance), 128 dimensions provide rich identity capacity without overfitting ~1,176 training identities, while `margin = 0.5` enforces a clear separation gap without gradient collapse.
3. **Gallery Matching (`backend/gallery.py`)**:
   - Stores enrolled embeddings in `backend/gallery_db/gallery.json` and computes L2-normalized **class centroids** per person.
   - Unknown-person detection rejects any query whose minimum Euclidean distance exceeds the calibrated `distance_threshold`.

---

## Folder Structure

```text
facial-recognition-project/
├── backend/
│   ├── app.py                  # FastAPI server, endpoints, static frontend serving
│   ├── gallery.py              # Persistent JSON gallery & centroid matching
│   └── gallery_db/             # Persisted enrolled identities (gitignored)
├── data/
│   ├── raw/                    # LFW raw dataset (gitignored)
│   └── processed/              # Metadata & zero-overlap split CSVs (gitignored)
├── frontend/
│   ├── index.html              # 5-tab dashboard (Image, Video, Webcam, Enrol, Gallery)
│   ├── css/styles.css          # Custom dark theme & canvas overlay styling
│   └── js/app.js               # jQuery/Canvas logic & API integration
├── notebooks/
│   └── 01_lfw_exploration.ipynb
├── outputs/
│   └── plots/                  # EDA, training curves, ROC, histograms, PCA/t-SNE
├── saved_models/
│   ├── siamese_best.pth        # Trained PyTorch weights
│   └── model_config.json       # Hyperparameters, preprocessing & threshold
├── src/
│   ├── data/
│   │   ├── download_lfw.py     # LFW download & zero-overlap identity splits
│   │   ├── explore_lfw.py      # Dataset statistics & EDA plots
│   │   ├── face_detector.py    # OpenCV face cropping & glasses detection
│   │   └── triplet_dataset.py  # LFWTripletDataset, PKBatchSampler, triplet mining
│   ├── models/
│   │   ├── siamese_net.py      # Custom Residual CNN Siamese Network
│   │   └── triplet_loss.py     # Custom Triplet Margin Loss
│   ├── training/
│   │   ├── train.py            # Training & validation pipeline
│   │   └── compare_mining.py   # Easy vs Semi-Hard vs Hard mining experiment
│   ├── evaluation/
│   │   └── evaluate.py         # Standalone test script (no training code)
│   └── utils/
│       └── config.py           # Centralized paths & ModelConfig
├── tests/
│   ├── test_pipeline.py        # Unit tests for data, mining, model, loss, eval
│   └── test_api.py             # FastAPI endpoint & gallery integration tests
├── requirements.txt
└── README.md
```

---

## Setup & Installation

```bash
git clone https://github.com/zunairkashif/facial-recognition-project.git
cd facial-recognition-project

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Dataset Download & Exploration

The LFW dataset is downloaded automatically via `scikit-learn` (`fetch_lfw_people`) into `data/raw/` (excluded from Git):

```bash
python -m src.data.explore_lfw
```

This generates:
- `data/processed/train_split.csv`, `val_split.csv`, `test_split.csv` (strictly zero identity overlap)
- `outputs/lfw_exploration_summary.json`
- EDA plots in `outputs/plots/` (`lfw_images_per_person_hist.png`, `lfw_top_identities.png`, `lfw_image_dimensions.png`, `lfw_split_distribution.png`, `lfw_sample_faces.png`)

You can also view/run `notebooks/01_lfw_exploration.ipynb`.

---

## Training & Mining Comparison

1. **Compare Easy, Semi-Hard, and Hard Triplet Mining**:
   ```bash
   python -m src.training.compare_mining
   ```
2. **Train the Main Siamese Model**:
   ```bash
   python -m src.training.train --epochs 10 --batches 40 --strategy semi-hard
   ```
   Saves `saved_models/siamese_best.pth`, `saved_models/model_config.json`, `outputs/training_history.json`, and `outputs/plots/training_curves.png`.

---

## Standalone Evaluation

Run the independent evaluation script (loads saved weights and config with zero training code):

```bash
python -m src.evaluation.evaluate
```

Generates `outputs/evaluation_results.json` and plots (`test_roc_curve.png`, `test_distance_histogram.png`, `test_embedding_pca_tsne.png`, `test_prediction_examples.png`).

---

## Running the Application (Backend + Frontend)

Start the FastAPI server from the repository root:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

### API Endpoints
- `GET /api/health` — Server & model status, active threshold, gallery count
- `POST /api/recognize/image` — Upload an image, returns face bounding boxes, identity, distance, confidence, glasses flag, latency, and FPS
- `POST /api/recognize/video` — Upload a video with `frame_skip` (2–4), returns smoothed frame-by-frame timeline and FPS
- `POST /api/recognize/frame` — Live webcam frame endpoint with configurable `frame_skip` and box smoothing
- `POST /api/gallery/enroll` — Enrol a person (`name` + one or more face photos)
- `GET /api/gallery` — List enrolled people
- `DELETE /api/gallery/{name}` — Remove an enrolled person
- `POST /api/config/threshold` — Update distance threshold at runtime

---

## Running Tests

```bash
python -m pytest tests/ -v
```

All 11 automated tests (`tests/test_pipeline.py` and `tests/test_api.py`) pass.

---

## Results

### LFW Dataset Summary & Zero-Overlap Splits
- **Total images**: 13,233 (`250x250` RGB) across **5,749 unique identities** (4,069 single-image, 1,680 multi-image; min 1, max 530 images/person).
- **Train split**: 6,549 images (1,176 identities)
- **Validation split**: 1,313 images (252 identities)
- **Test split**: 1,302 images (252 identities) — strictly zero identity overlap.

### Triplet Mining Comparison (4 Epochs, 30 Batches/Epoch)
| Strategy | Final Train Loss | Final Val Loss | Best Val ROC-AUC |
| :--- | :---: | :---: | :---: |
| Easy | 0.0238 | 0.4659 | 0.5800 |
| Semi-Hard | 0.4242 | 0.3863 | 0.6443 |
| Hard | 0.5227 | 0.4933 | 0.6928 |

### Main Model Training & Test Evaluation (10 Epochs, Semi-Hard Mining)
- **Best Validation ROC-AUC**: `0.7475` (calibrated distance threshold: `1.1213`)
- **Unseen Test Verification (1,200 pairs)**:
  - **ROC-AUC**: `0.7770`
  - **Accuracy**: `70.42%`
- **Generated Plots** (`outputs/plots/`):
  - `lfw_images_per_person_hist.png`, `lfw_top_identities.png`, `lfw_image_dimensions.png`, `lfw_split_distribution.png`, `lfw_sample_faces.png`
  - `mining_strategy_comparison.png`, `training_curves.png`
  - `test_roc_curve.png`, `test_distance_histogram.png`, `test_embedding_pca_tsne.png`, `test_prediction_examples.png`

---

## Troubleshooting
- **No face detected**: Ensure the photo has a clear, front-facing, well-lit face.
- **Webcam blocked**: Allow camera permissions in your browser for `http://127.0.0.1:8000` (or `localhost:8000`).
- **Server offline**: Confirm `uvicorn backend.app:app --host 127.0.0.1 --port 8000` is running in the project root.
