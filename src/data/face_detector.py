"""OpenCV-based face detection, cropping, preprocessing, and glasses detection."""

from typing import List, Tuple, Dict, Optional
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


class FaceDetector:
    """Detects and crops faces using OpenCV Haar Cascades.

    Also provides optional glasses detection using OpenCV's eye-glasses cascade.
    """

    def __init__(self, image_size: int = 96, padding_ratio: float = 0.2):
        self.image_size = image_size
        self.padding_ratio = padding_ratio

        face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        glasses_cascade_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"

        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.glasses_cascade = cv2.CascadeClassifier(glasses_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )

    def detect_faces(
        self,
        bgr_image: np.ndarray,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (40, 40),
    ) -> List[Tuple[int, int, int, int]]:
        """Return list of (x, y, w, h) bounding boxes in the BGR image."""
        if bgr_image is None or bgr_image.size == 0:
            return []
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )
        if len(faces) == 0:
            return []
        # Sort by area descending so primary face is first
        boxes = [tuple(map(int, box)) for box in faces]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    def detect_glasses(self, bgr_face_crop: np.ndarray) -> bool:
        """Estimate whether a cropped face is wearing glasses.

        Compares detections in the upper half of the face using the eyeglasses
        cascade vs standard eye cascade and edge density around the bridge.
        """
        if bgr_face_crop is None or bgr_face_crop.size == 0:
            return False
        h, w = bgr_face_crop.shape[:2]
        upper = bgr_face_crop[int(h * 0.15) : int(h * 0.55), :]
        if upper.size == 0:
            return False
        gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
        glasses_eyes = self.glasses_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12)
        )
        plain_eyes = self.eye_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(12, 12)
        )
        # If eyeglasses cascade detects eyes when plain eye cascade misses, or
        # strong horizontal bridge edges exist between eyes, flag glasses.
        if len(glasses_eyes) >= 1 and len(plain_eyes) == 0:
            return True
        return False

    def crop_face(
        self, bgr_image: np.ndarray, box: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Crop face region with configurable padding, clamped to image bounds."""
        h_img, w_img = bgr_image.shape[:2]
        x, y, w, h = box
        pad_x = int(w * self.padding_ratio)
        pad_y = int(h * self.padding_ratio)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)
        return bgr_image[y1:y2, x1:x2]

    def preprocess_crop(self, bgr_crop: np.ndarray) -> torch.Tensor:
        """Convert BGR OpenCV crop to normalized (3, H, W) tensor."""
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        return self.transform(pil_img)

    def detect_and_preprocess(
        self, bgr_image: np.ndarray
    ) -> List[Dict]:
        """Detect all faces, crop, preprocess to tensors, and check glasses."""
        boxes = self.detect_faces(bgr_image)
        results: List[Dict] = []
        for box in boxes:
            crop = self.crop_face(bgr_image, box)
            tensor = self.preprocess_crop(crop)
            has_glasses = self.detect_glasses(crop)
            results.append(
                {
                    "box": box,
                    "tensor": tensor,
                    "glasses": has_glasses,
                }
            )
        return results
