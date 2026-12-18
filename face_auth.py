"""
Simple Face Recognition Module (Enrollment, 1:1 Verification, 1:N Identification).

Uses DeepFace automatically when installed, and falls back cleanly to a
lightweight OpenCV (Haar Face Detection + Mean-Centered HOG/Face Descriptor)
so the project runs immediately on any machine.
"""
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


DATABASE_DIR = Path(__file__).resolve().parent / "database"
DATABASE_DIR.mkdir(exist_ok=True)

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_HOG = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)


def has_deepface() -> bool:
    try:
        import deepface  # noqa: F401
        return True
    except Exception:
        return False


def get_backend_name() -> str:
    return "DeepFace (ArcFace)" if has_deepface() else "OpenCV (Haar + HOG)"


def default_threshold() -> float:
    return 0.62 if has_deepface() else 0.72


def load_image_bgr(source) -> np.ndarray:
    """Load an image from file path, Streamlit uploader/camera, PIL, or ndarray into BGR."""
    if isinstance(source, np.ndarray):
        return source.copy()
    if isinstance(source, (str, Path)):
        pil_img = Image.open(source).convert("RGB")
    elif isinstance(source, Image.Image):
        pil_img = source.convert("RGB")
    elif hasattr(source, "getvalue"):
        pil_img = Image.open(io.BytesIO(source.getvalue())).convert("RGB")
    else:
        pil_img = Image.open(io.BytesIO(source.read())).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def sanitize_name(username: str) -> str:
    return "".join(c for c in username if c.isalnum() or c in (" ", "_", "-")).strip()


def list_users() -> List[str]:
    """Return sorted list of enrolled usernames in database/."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p.stem for p in DATABASE_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts)


def get_user_image_path(username: str) -> Optional[Path]:
    safe = sanitize_name(username)
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        candidate = DATABASE_DIR / f"{safe}{ext}"
        if candidate.exists():
            return candidate
    return None


def detect_face(img_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Detect the largest frontal face (x, y, w, h) or return None."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(36, 36))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(w), int(h)


def draw_face_box(img_bgr: np.ndarray) -> np.ndarray:
    """Draw a bounding box around the detected face for UI preview."""
    vis = img_bgr.copy()
    box = detect_face(vis)
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(vis, (x, y), (x + w, y + h), (40, 220, 100), 2)
        cv2.putText(vis, "Face Detected", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 100), 2)
    else:
        cv2.putText(vis, "No Face Detected", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 60, 255), 2)
    return vis


def extract_embedding(img_bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Extract a normalized face feature vector.
    Returns (embedding_vector, face_detected_bool).
    """
    box = detect_face(img_bgr)
    face_detected = box is not None

    if has_deepface():
        from deepface import DeepFace
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        reps = DeepFace.represent(
            img_path=rgb,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=False,
        )
        vec = np.array(reps[0]["embedding"], dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-8), face_detected

    # Lightweight OpenCV fallback: mean-centered HOG gradients + normalized face appearance
    if box is not None:
        x, y, w, h = box
        roi = img_bgr[y : y + h, x : x + w]
    else:
        ih, iw = img_bgr.shape[:2]
        roi = img_bgr[int(ih * 0.15) : int(ih * 0.85), int(iw * 0.15) : int(iw * 0.85)]

    roi_128 = cv2.resize(roi, (128, 128), interpolation=cv2.INTER_AREA)
    gray_128 = cv2.cvtColor(roi_128, cv2.COLOR_BGR2GRAY)

    # Mean-centered HOG captures facial geometry & drops cleanly under noise/blur
    hog_vec = _HOG.compute(gray_128).ravel().astype(np.float32)
    hog_vec = hog_vec - float(np.mean(hog_vec))
    hog_vec /= max(float(np.linalg.norm(hog_vec)), 1e-8)

    # Mean-centered 48x48 intensity structure captures fine texture & illumination loss
    small = cv2.resize(gray_128, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small = small - float(np.mean(small))
    small /= max(float(np.linalg.norm(small)), 1e-8)

    vec = np.concatenate([hog_vec * 0.70, small * 0.30])
    return vec / max(float(np.linalg.norm(vec)), 1e-8), face_detected


def compare_embeddings(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Cosine similarity clamped to [0.0, 1.0]."""
    sim = float(np.dot(vec1, vec2))
    return round(float(np.clip(sim, 0.0, 1.0)), 4)


def enroll_face(username: str, img_bgr: np.ndarray) -> Tuple[bool, str]:
    """Save a user's face image to database/{username}.jpg."""
    safe = sanitize_name(username)
    if not safe:
        return False, "Username cannot be empty."
    out_path = DATABASE_DIR / f"{safe}.jpg"
    if out_path.exists():
        return False, f"User '{safe}' already exists in database."
    cv2.imwrite(str(out_path), img_bgr)
    return True, f"Enrolled '{safe}' successfully."


def delete_user(username: str) -> bool:
    path = get_user_image_path(username)
    if path and path.exists():
        path.unlink()
        return True
    return False


def verify_face(username: str, probe_bgr: np.ndarray, threshold: Optional[float] = None) -> Dict:
    """1:1 Verification: check if probe_bgr matches the enrolled user."""
    thr = default_threshold() if threshold is None else float(threshold)
    reg_path = get_user_image_path(username)
    if reg_path is None:
        return {"authenticated": False, "score": 0.0, "threshold": thr, "face_detected": False, "message": f"User '{username}' not found."}

    reg_vec, _ = extract_embedding(load_image_bgr(reg_path))
    probe_vec, face_detected = extract_embedding(probe_bgr)

    score = compare_embeddings(probe_vec, reg_vec)
    authenticated = face_detected and (score >= thr)

    if not face_detected:
        msg = "Not Authenticated — Face could not be detected (heavy noise or blur)."
    elif authenticated:
        msg = f"Authenticated as '{username}' (Similarity = {score:.3f} >= {thr:.2f})"
    else:
        msg = f"Not Authenticated for '{username}' (Similarity = {score:.3f} < {thr:.2f})"

    return {
        "authenticated": authenticated,
        "claimed_user": username,
        "predicted_user": username if authenticated else "REJECTED",
        "score": score,
        "threshold": thr,
        "face_detected": face_detected,
        "registered_path": str(reg_path),
        "message": msg,
    }


def identify_face(probe_bgr: np.ndarray, threshold: Optional[float] = None) -> Dict:
    """1:N Identification: find who this face belongs to across all users in database/."""
    thr = default_threshold() if threshold is None else float(threshold)
    users = list_users()
    if not users:
        return {"authenticated": False, "predicted_user": "UNKNOWN", "top_score": 0.0, "threshold": thr, "face_detected": False, "all_scores": [], "message": "Database is empty."}

    probe_vec, face_detected = extract_embedding(probe_bgr)

    scores = []
    for user in users:
        reg_path = get_user_image_path(user)
        reg_vec, _ = extract_embedding(load_image_bgr(reg_path))
        scores.append({"user": user, "similarity": compare_embeddings(probe_vec, reg_vec), "path": str(reg_path)})

    scores.sort(key=lambda item: item["similarity"], reverse=True)
    best = scores[0]
    authenticated = face_detected and (best["similarity"] >= thr)
    predicted = best["user"] if authenticated else "UNKNOWN"

    if not face_detected:
        msg = "Not Authenticated — No face detected in image."
    elif authenticated:
        msg = f"Identified & Authenticated as '{predicted}' (Similarity = {best['similarity']:.3f} >= {thr:.2f})"
    else:
        msg = f"Not Authenticated — Closest match '{best['user']}' ({best['similarity']:.3f}) is below threshold {thr:.2f}."

    return {
        "authenticated": authenticated,
        "predicted_user": predicted,
        "top_score": best["similarity"],
        "threshold": thr,
        "face_detected": face_detected,
        "all_scores": scores,
        "message": msg,
    }
