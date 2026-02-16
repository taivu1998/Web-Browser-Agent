import base64
import logging
import random
import io
import os
import torch
import numpy as np
from PIL import Image

def seed_everything(seed: int = 42):
    """Sets the random seed for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def setup_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    """Configures a standard logger with console and file handlers."""
    os.makedirs(log_dir, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    
    file_handler = logging.FileHandler(os.path.join(log_dir, "run.log"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
        
    return logger

def encode_image(image_bytes: bytes, max_dim: int = 1024, quality: int = 70) -> str:
    """
    Resizes and compresses image to optimize Latency & Token Costs.
    Returns: Base64 string.
    """
    img = Image.open(io.BytesIO(image_bytes))
    
    # Resize Logic
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim))
        
    # Compress Logic
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
        
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def calculate_pixel_diff(img_a_bytes: bytes, img_b_bytes: bytes) -> float:
    """Calculates normalized pixel difference (0.0 to 1.0) for Verification."""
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
    with open(filepath, 'wb') as f:
        f.write(image_bytes)