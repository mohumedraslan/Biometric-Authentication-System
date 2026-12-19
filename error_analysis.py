"""Authentication Error Detection, Logging & Noise Impact Error-Rate Analysis."""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from face_auth import (
    compare_embeddings,
    default_threshold,
    extract_embedding,
    get_user_image_path,
    list_users,
    load_image_bgr,
)
from noise_utils import NOISE_TYPES, apply_noise, calculate_psnr


LOG_FILE = Path(__file__).resolve().parent / "auth_log.json"


def detect_auth_error(
    mode: str,
    authenticated: bool,
    face_detected: bool,
    claimed_user: Optional[str] = None,
    predicted_user: Optional[str] = None,
    true_user: Optional[str] = None,
) -> str:
    """
    Classify the authentication result into a clear error category:
    - NO_FACE_ERROR     : Image too noisy/blurred to detect a face
    - FALSE_ACCEPT      : Impostor was wrongly authenticated (FAR / Type II Error)
    - FALSE_REJECT      : Genuine user was wrongly rejected (FRR / Type I Error)
    - MISIDENTIFICATION : 1:N identified the wrong enrolled person
    - TRUE_ACCEPT       : Genuine user correctly authenticated
    - TRUE_REJECT       : Impostor correctly rejected
    - UNLABELED         : Live test without ground-truth label
    """
    if not face_detected:
        return "NO_FACE_ERROR"
    if not true_user or true_user == "(Not Specified)":
        return "UNLABELED"

    if mode == "verification":
        is_genuine = (true_user == claimed_user)
        if is_genuine and authenticated:
            return "TRUE_ACCEPT"
        if is_genuine and not authenticated:
            return "FALSE_REJECT"
        if not is_genuine and authenticated:
            return "FALSE_ACCEPT"
        return "TRUE_REJECT"

    # 1:N Identification mode
    if true_user == "IMPOSTOR":
        return "FALSE_ACCEPT" if authenticated else "TRUE_REJECT"
    if not authenticated:
        return "FALSE_REJECT"
    if predicted_user == true_user:
        return "TRUE_ACCEPT"
    return "MISIDENTIFICATION"


def log_event(record: Dict) -> None:
    """Append an authentication attempt to auth_log.json."""
    logs = load_logs()
    record = dict(record)
    record["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logs.insert(0, record)
    LOG_FILE.write_text(json.dumps(logs[:300], indent=2), encoding="utf-8")


def load_logs() -> List[Dict]:
    if not LOG_FILE.exists():
        return []
    try:
        return json.loads(LOG_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def clear_logs() -> None:
    if LOG_FILE.exists():
        LOG_FILE.unlink()


def run_noise_experiment(
    noise_types: List[str],
    levels: List[float],
    threshold: Optional[float] = None,
) -> pd.DataFrame:
    """
    Measure how each noise type & severity affects Face Authentication:
    computes PSNR (dB), Accuracy (%), Error Rate (%), FAR (%), FRR (%),
    No-Face Detection Errors, and Average Genuine Similarity Score.
    """
    thr = default_threshold() if threshold is None else float(threshold)
    users = list_users()
    if not users:
        raise ValueError("Enroll at least one face in database/ before running the experiment.")

    # Load clean reference images & embeddings for all enrolled users
    gallery = {}
    for u in users:
        img = load_image_bgr(get_user_image_path(u))
        vec, _ = extract_embedding(img)
        gallery[u] = {"img": img, "vec": vec}

    # Build a deterministic non-matching impostor image if only 1 user is enrolled
    rng = np.random.default_rng(123)
    fallback_impostor_vec = None
    if len(users) == 1:
        sample_shape = gallery[users[0]]["img"].shape
        fake_img = rng.integers(0, 255, size=sample_shape, dtype=np.uint8)
        fallback_impostor_vec, _ = extract_embedding(fake_img)

    rows = []
    for ntype in noise_types:
        for lvl in levels:
            ta = fr = fa = tr = no_face = 0
            recognition_failures = incorrect_predictions = correct_predictions = 0
            psnrs, gen_scores = [], []

            for u in users:
                clean_img = gallery[u]["img"]
                noisy_img = apply_noise(clean_img, ntype, lvl)
                psnrs.append(calculate_psnr(clean_img, noisy_img))

                try:
                    probe_vec, face_ok = extract_embedding(noisy_img)
                except cv2.error as e:
                    print(f"Detection error: {e}")
                    probe_vec, face_ok = None, False

                if not face_ok or probe_vec is None:
                    no_face += 1
                    fr += 1
                    continue

                identity_scores = {
                    candidate: compare_embeddings(probe_vec, gallery[candidate]["vec"])
                    for candidate in users
                }
                predicted_user = max(identity_scores, key=identity_scores.get)
                if identity_scores[predicted_user] < thr:
                    recognition_failures += 1
                elif predicted_user == u:
                    correct_predictions += 1
                else:
                    incorrect_predictions += 1

                # 1. Genuine check (same user: noisy probe vs clean enrolled image)
                gen_score = compare_embeddings(probe_vec, gallery[u]["vec"])
                gen_scores.append(gen_score)
                if gen_score >= thr:
                    ta += 1
                else:
                    fr += 1

                # 2. Impostor checks (probe vs every other enrolled user)
                other_users = [o for o in users if o != u]
                if other_users:
                    for other in other_users:
                        imp_score = compare_embeddings(probe_vec, gallery[other]["vec"])
                        if imp_score >= thr:
                            fa += 1
                        else:
                            tr += 1
                else:
                    imp_score = compare_embeddings(fallback_impostor_vec, gallery[u]["vec"])
                    if imp_score >= thr:
                        fa += 1
                    else:
                        tr += 1

            total_gen = ta + fr
            total_imp = fa + tr
            total = total_gen + total_imp

            far = (fa / total_imp) * 100.0 if total_imp else 0.0
            frr = (fr / total_gen) * 100.0 if total_gen else 0.0
            accuracy = ((ta + tr) / total) * 100.0 if total else 0.0
            error_rate = 100.0 - accuracy

            rows.append({
                "Noise Type": NOISE_TYPES.get(ntype, ntype),
                "Noise Level": round(float(lvl), 2),
                "PSNR (dB)": round(float(np.mean(psnrs)), 2),
                "Avg Genuine Score": round(float(np.mean(gen_scores)), 3) if gen_scores else float("nan"),
                "Accuracy (%)": round(accuracy, 1),
                "Error Rate (%)": round(error_rate, 1),
                "FAR (%)": round(far, 1),
                "FRR (%)": round(frr, 1),
                "No-Face Errors": no_face,
                "Face Detection Failures": no_face,
                "Face Recognition Failures": recognition_failures,
                "Incorrect Identity Predictions": incorrect_predictions,
                "Correct Identity Predictions": correct_predictions,
            })

    return pd.DataFrame(rows)
