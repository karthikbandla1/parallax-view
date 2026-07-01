import numpy as np
import cv2
from PIL import Image
from engines.models import load_depth_model

def normalize_depth(depth_image):
    depth_array = np.array(depth_image).astype("float32")
    mn, mx = depth_array.min(), depth_array.max()
    if mx - mn < 1e-6:
        return np.zeros_like(depth_array, dtype=np.uint8)
    return (((depth_array - mn) / (mx - mn)) * 255).astype(np.uint8)

def estimate_depth(image_rgb):
    model = load_depth_model()
    pred = model(image_rgb)
    return normalize_depth(pred["depth"])

def colorize_depth(depth_gray):
    return cv2.applyColorMap(depth_gray, cv2.COLORMAP_INFERNO)

def save_depth_outputs(image_rgb, depth_gray, gray_path, color_path, compare_path):
    Image.fromarray(depth_gray).save(gray_path)
    color = colorize_depth(depth_gray)
    cv2.imwrite(color_path, color)

    original = image_rgb.convert("RGB")
    depth_color = Image.open(color_path).convert("RGB").resize(original.size)

    w, h = original.size
    canvas = Image.new("RGB", (w * 2, h), "white")
    canvas.paste(original, (0, 0))
    canvas.paste(depth_color, (w, 0))
    canvas.save(compare_path)
