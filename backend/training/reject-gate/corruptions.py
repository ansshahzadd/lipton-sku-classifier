"""
Synthetic "bad crop" generators for training the reject gate (Stage 3a):

  gaussian_blur   -- out-of-focus lens blur
  motion_blur     -- directional smear from camera shake, random angle
  jpeg            -- heavy JPEG re-compression blocking artifacts
  downscale       -- resolution loss (shrink then re-enlarge)

(underexposure, noise, occlusion were dropped on request.)

Every function takes a PIL RGB image and a `severity` in [0, 1] (0 = no
damage, 1 = worst calibrated damage) and returns a new PIL RGB image.
Actual parameter ranges per type were picked by calibrate_corruption.py,
which measures how much each severity actually shifts the DINOv3
embedding -- not guessed as a flat percentage -- since the reject gate is
trained on the embedding, not raw pixels, and DINOv3 is robust enough that
a "50% blur" in PIL terms can be almost invisible to it.
"""

from io import BytesIO

import cv2
import numpy as np
import random
from PIL import Image, ImageFilter


def gaussian_blur(img, severity):
    radius = 1.0 + severity * 7.0  # 1px (mild) -> 8px (heavy) radius
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def motion_blur(img, severity):
    ksize = max(3, int(round(3 + severity * 22)) | 1)  # 3px -> 25px, odd
    angle = random.uniform(0, 180)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    center = (ksize / 2 - 0.5, ksize / 2 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    total = kernel.sum()
    if total > 0:
        kernel /= total
    arr = np.array(img.convert("RGB"))
    blurred = cv2.filter2D(arr, -1, kernel)
    return Image.fromarray(blurred)


def jpeg_compression(img, severity):
    quality = int(round(30 - severity * 27))  # quality 30 (mild) -> 3 (heavy)
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=max(1, quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def downscale(img, severity):
    factor = 0.35 - severity * 0.25  # keep 35% of pixels (mild) -> 10% (heavy)
    w, h = img.size
    small = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


CORRUPTIONS = {
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "jpeg": jpeg_compression,
    "downscale": downscale,
}
