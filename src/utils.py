import base64
import io
import logging
import os
import random

import numpy as np
import torch
from PIL import Image


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _has_stream_handler(logger: logging.Logger) -> bool:
    """Check whether a logger already has a stream handler attached."""
    return any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )


def _has_file_handler(logger: logging.Logger, file_path: str) -> bool:
    """Check whether a logger already writes to the same file."""
    normalized = os.path.abspath(file_path)
    return any(
        isinstance(handler, logging.FileHandler)
        and getattr(handler, "baseFilename", None) == normalized
        for handler in logger.handlers
    )


def setup_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    """Configure a logger with idempotent console and file handlers."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "run.log")
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not _has_stream_handler(logger):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if not _has_file_handler(logger, log_file):
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def encode_image(image_bytes: bytes, max_dim: int = 1024, quality: int = 70) -> str:
    """
    Resize and compress image bytes for API efficiency.
    Returns a base64 string.
    """
    image = Image.open(io.BytesIO(image_bytes))

    if max(image.size) > max_dim:
        image.thumbnail((max_dim, max_dim))

    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def calculate_pixel_diff(img_a_bytes: bytes, img_b_bytes: bytes) -> float:
    """Calculate normalized pixel difference (0.0 to 1.0) for verification."""
    if not img_a_bytes or not img_b_bytes:
        return 1.0

    img_a = Image.open(io.BytesIO(img_a_bytes)).resize((256, 256)).convert("L")
    img_b = Image.open(io.BytesIO(img_b_bytes)).resize((256, 256)).convert("L")

    arr_a = np.array(img_a, dtype=np.float32)
    arr_b = np.array(img_b, dtype=np.float32)

    diff = np.abs(arr_a - arr_b)
    return np.mean(diff) / 255.0


def save_screenshot(image_bytes: bytes, filepath: str) -> None:
    """Save screenshot bytes to a file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as file:
        file.write(image_bytes)
