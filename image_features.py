"""Shared image preprocessing for notebook training and web inference."""

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog


def thumbnail(image):
    """Apply EXIF orientation and preserve the entire image at a fixed size."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", image.size, (128, 128, 128, 255))
    background.alpha_composite(image)
    return ImageOps.pad(
        background.convert("RGB"), (96, 96), Image.Resampling.LANCZOS,
        color=(128, 128, 128),
    )


def extract_features(rgb):
    gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255
    edges = hog(gray, orientations=9, pixels_per_cell=(12, 12),
                cells_per_block=(2, 2), block_norm="L2-Hys")
    colors = np.asarray(rgb.resize((12, 12), Image.Resampling.BOX),
                        dtype=np.float32).ravel() / 255
    return np.concatenate((edges, colors))

