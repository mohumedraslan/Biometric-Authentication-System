"""Simple image noise generators and PSNR quality measurement."""
import cv2
import numpy as np


NOISE_TYPES = {
    "none": "No Noise (Clean)",
    "gaussian": "Gaussian Noise",
    "salt_pepper": "Salt & Pepper Noise",
    "gaussian_blur": "Gaussian Blur",
    "motion_blur": "Motion Blur",
    "darkness": "Low Light / Darkness",
}


def add_gaussian_noise(img: np.ndarray, level: float) -> np.ndarray:
    """Add random Gaussian (sensor) noise. level in [0.0, 1.0]."""
    if level <= 0:
        return img.copy()
    rng = np.random.default_rng(42)
    sigma = level * 110.0
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_and_pepper(img: np.ndarray, level: float) -> np.ndarray:
    """Randomly set pixels to pure white (salt) or pure black (pepper)."""
    if level <= 0:
        return img.copy()
    rng = np.random.default_rng(42)
    out = img.copy()
    prob = level * 0.50
    mask = rng.random(out.shape[:2])
    out[mask < prob / 2] = 255
    out[(mask >= prob / 2) & (mask < prob)] = 0
    return out


def add_gaussian_blur(img: np.ndarray, level: float) -> np.ndarray:
    """Apply resolution-aware out-of-focus Gaussian blur."""
    if level <= 0:
        return img.copy()
    min_dim = min(img.shape[:2])
    k = max(3, int(round(level * min_dim * 0.14)) | 1)
    return cv2.GaussianBlur(img, (k, k), 0)


def add_motion_blur(img: np.ndarray, level: float) -> np.ndarray:
    """Apply resolution-aware horizontal camera-shake motion blur."""
    if level <= 0:
        return img.copy()
    min_dim = min(img.shape[:2])
    size = max(3, int(round(level * min_dim * 0.16)) | 1)
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    return cv2.filter2D(img, -1, kernel)


def add_darkness(img: np.ndarray, level: float) -> np.ndarray:
    """Simulate poor / low-light illumination."""
    if level <= 0:
        return img.copy()
    factor = max(0.05, (1.0 - level * 0.92) ** 1.6)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_noise(img: np.ndarray, noise_type: str, level: float) -> np.ndarray:
    """Apply the selected noise type at severity level in [0.0, 1.0]."""
    level = float(np.clip(level, 0.0, 1.0))
    if noise_type == "none" or level <= 0.0:
        return img.copy()
    if noise_type == "gaussian":
        return add_gaussian_noise(img, level)
    if noise_type == "salt_pepper":
        return add_salt_and_pepper(img, level)
    if noise_type == "gaussian_blur":
        return add_gaussian_blur(img, level)
    if noise_type == "motion_blur":
        return add_motion_blur(img, level)
    if noise_type == "darkness":
        return add_darkness(img, level)
    raise ValueError(f"Unknown noise type: {noise_type}")


def calculate_psnr(clean_bgr: np.ndarray, noisy_bgr: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB). Higher = cleaner image."""
    mse = float(np.mean((clean_bgr.astype(np.float64) - noisy_bgr.astype(np.float64)) ** 2))
    if mse <= 1e-10:
        return 100.0
    return round(float(10.0 * np.log10((255.0 ** 2) / mse)), 2)
