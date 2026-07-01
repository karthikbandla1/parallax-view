import numpy as np
import cv2
from PIL import Image
from engines.models import load_sky_model

def apply_sensitivity_to_mask(mask_np, sensitivity):
    sensitivity = max(1, min(100, int(sensitivity)))
    mask_np = np.where(mask_np > 90, 255, 0).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)

    if sensitivity > 50:
        iterations = int((sensitivity - 50) / 10) + 1
        mask_np = cv2.dilate(mask_np, kernel, iterations=iterations)
    elif sensitivity < 50:
        iterations = int((50 - sensitivity) / 10) + 1
        mask_np = cv2.erode(mask_np, kernel, iterations=iterations)

    return cv2.GaussianBlur(mask_np, (11, 11), 0)

def sky_mask_ai(image_rgb, sensitivity=50):
    segmenter = load_sky_model()
    segments = segmenter(image_rgb)
    w, h = image_rgb.size
    sky_mask = Image.new("L", (w, h), 0)

    for segment in segments:
        label = segment.get("label", "").lower()
        if "sky" in label:
            mask = segment["mask"].convert("L").resize((w, h))
            sky_mask = Image.fromarray(
                np.maximum(np.array(sky_mask), np.array(mask)).astype(np.uint8)
            )

    return Image.fromarray(apply_sensitivity_to_mask(np.array(sky_mask), sensitivity)).convert("L")

def remove_sky(image_rgb, sensitivity=50):
    mask = sky_mask_ai(image_rgb, sensitivity)
    mask_np = np.array(mask)
    rgba = image_rgb.convert("RGBA")
    rgba.putalpha(Image.fromarray((255 - mask_np).astype(np.uint8)))

    bg = Image.new("RGBA", rgba.size, (15, 23, 42, 255))
    bg.alpha_composite(rgba)
    preview = bg.convert("RGB")
    return rgba, preview, mask
