import os
import math
import numpy as np
import cv2
from PIL import Image, ImageFilter
from config import LAYER_FOLDER, OUTPUT_FOLDER
from engines.segmentation_engine import remove_sky

def make_layer(image_rgba, mask, blur=3):
    mask_img = Image.fromarray(mask).convert("L")
    if blur > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(blur))

    layer = image_rgba.copy()
    existing_alpha = np.array(layer.getchannel("A")).astype(np.float32)
    mask_alpha = np.array(mask_img).astype(np.float32)
    final_alpha = (existing_alpha * (mask_alpha / 255.0)).astype(np.uint8)
    layer.putalpha(Image.fromarray(final_alpha))
    return layer

def create_depth_layers(image_rgb, depth_gray, unique_id, sky_sensitivity=50, max_w=1000):
    image_rgb = image_rgb.convert("RGB")
    depth = Image.fromarray(depth_gray).convert("L").resize(image_rgb.size)

    if image_rgb.width > max_w:
        ratio = max_w / image_rgb.width
        new_size = (max_w, int(image_rgb.height * ratio))
        image_rgb = image_rgb.resize(new_size)
        depth = depth.resize(new_size)

    no_sky_rgba, no_sky_preview, sky_mask = remove_sky(image_rgb, sensitivity=sky_sensitivity)
    depth_np = np.array(depth)

    foreground_mask = (depth_np > 170).astype(np.uint8) * 255
    middle_mask = ((depth_np > 85) & (depth_np <= 190)).astype(np.uint8) * 255
    background_mask = (depth_np <= 120).astype(np.uint8) * 255

    full_background = no_sky_preview.filter(ImageFilter.GaussianBlur(6))
    background_layer = make_layer(no_sky_rgba, background_mask, blur=6)
    middle_layer = make_layer(no_sky_rgba, middle_mask, blur=5)
    foreground_layer = make_layer(no_sky_rgba, foreground_mask, blur=4)

    full_path = os.path.join(LAYER_FOLDER, unique_id + "_full_bg.png")
    bg_path = os.path.join(LAYER_FOLDER, unique_id + "_bg.png")
    mid_path = os.path.join(LAYER_FOLDER, unique_id + "_mid.png")
    fg_path = os.path.join(LAYER_FOLDER, unique_id + "_fg.png")
    no_sky_path = os.path.join(OUTPUT_FOLDER, unique_id + "_no_sky.png")
    sky_mask_path = os.path.join(OUTPUT_FOLDER, unique_id + "_sky_mask.png")

    full_background.save(full_path)
    background_layer.save(bg_path)
    middle_layer.save(mid_path)
    foreground_layer.save(fg_path)
    no_sky_preview.save(no_sky_path)
    sky_mask.save(sky_mask_path)

    return {
        "full_bg": full_path,
        "background": bg_path,
        "middle": mid_path,
        "foreground": fg_path,
        "no_sky_preview": no_sky_path,
        "sky_mask": sky_mask_path,
    }

def shift_image_by_depth(image_rgb, depth_gray, strength=22, direction="right"):
    img = np.array(image_rgb.convert("RGB"))
    depth = np.array(Image.fromarray(depth_gray).convert("L").resize(image_rgb.size)).astype(np.float32) / 255.0
    h, w, _ = img.shape
    output = np.zeros_like(img)
    displacement = (depth - 0.5) * strength

    if direction == "left":
        displacement = -displacement

    for y in range(h):
        for x in range(w):
            nx = int(round(x + displacement[y, x]))
            if 0 <= nx < w:
                output[y, nx] = img[y, x]

    mask = np.all(output == 0, axis=2).astype(np.uint8) * 255
    if mask.sum() > 0:
        output = cv2.inpaint(output, mask, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(output)

def render_virtual_camera_frame(image_rgb, depth_gray, time_value, motion_strength=22, sky_sensitivity=50):
    camera_x = math.sin(time_value * math.pi * 2.0) * motion_strength
    camera_y = math.sin(time_value * math.pi * 4.0) * motion_strength * 0.25

    _, no_sky_preview, _ = remove_sky(image_rgb, sensitivity=sky_sensitivity)
    base = no_sky_preview.convert("RGB")

    depth_img = Image.fromarray(depth_gray).convert("L").resize(base.size)
    img = np.array(base)
    depth = np.array(depth_img).astype(np.float32) / 255.0

    h, w, _ = img.shape
    output = np.zeros_like(img)

    disp_x = (depth - 0.5) * camera_x
    disp_y = (depth - 0.5) * camera_y

    for y in range(h):
        for x in range(w):
            nx = int(round(x + disp_x[y, x]))
            ny = int(round(y + disp_y[y, x]))
            if 0 <= nx < w and 0 <= ny < h:
                output[ny, nx] = img[y, x]

    mask = np.all(output == 0, axis=2).astype(np.uint8) * 255
    if mask.sum() > 0:
        output = cv2.inpaint(output, mask, 3, cv2.INPAINT_TELEA)

    return Image.fromarray(output)
