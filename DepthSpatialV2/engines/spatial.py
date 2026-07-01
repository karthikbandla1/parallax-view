import os
import numpy as np
from PIL import Image
from config import OUTPUT_FOLDER
from engines.renderer import shift_image_by_depth

def create_anaglyph(left_img, right_img):
    left = np.array(left_img.convert("RGB"))
    right = np.array(right_img.convert("RGB"))
    out = np.zeros_like(left)
    out[:, :, 0] = left[:, :, 0]
    out[:, :, 1] = right[:, :, 1]
    out[:, :, 2] = right[:, :, 2]
    return Image.fromarray(out)

def create_spatial_outputs(image_rgb, depth_gray, unique_id, strength=22):
    left_eye = shift_image_by_depth(image_rgb, depth_gray, strength, "left")
    right_eye = shift_image_by_depth(image_rgb, depth_gray, strength, "right")
    anaglyph = create_anaglyph(left_eye, right_eye)

    left_path = os.path.join(OUTPUT_FOLDER, unique_id + "_left_eye.png")
    right_path = os.path.join(OUTPUT_FOLDER, unique_id + "_right_eye.png")
    anaglyph_path = os.path.join(OUTPUT_FOLDER, unique_id + "_anaglyph.png")
    stereo_path = os.path.join(OUTPUT_FOLDER, unique_id + "_stereo.png")

    left_eye.save(left_path)
    right_eye.save(right_path)
    anaglyph.save(anaglyph_path)

    w, h = image_rgb.size
    stereo = Image.new("RGB", (w * 2, h), "white")
    stereo.paste(left_eye, (0, 0))
    stereo.paste(right_eye, (w, 0))
    stereo.save(stereo_path)

    return {
        "left_eye": left_path,
        "right_eye": right_path,
        "anaglyph": anaglyph_path,
        "stereo": stereo_path,
    }
