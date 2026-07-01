import os
import uuid
from PIL import Image
from config import OUTPUT_FOLDER
from engines.depth_engine import estimate_depth, save_depth_outputs
from engines.renderer import create_depth_layers
from engines.spatial import create_spatial_outputs

def process_image(input_path, spatial_strength=22, sky_sensitivity=50):
    unique_id = str(uuid.uuid4())
    image = Image.open(input_path).convert("RGB")
    depth_gray = estimate_depth(image)

    gray_path = os.path.join(OUTPUT_FOLDER, unique_id + "_depth_gray.png")
    color_path = os.path.join(OUTPUT_FOLDER, unique_id + "_depth_color.png")
    compare_path = os.path.join(OUTPUT_FOLDER, unique_id + "_comparison.png")

    save_depth_outputs(image, depth_gray, gray_path, color_path, compare_path)
    spatial = create_spatial_outputs(image, depth_gray, unique_id, strength=spatial_strength)
    layers = create_depth_layers(image, depth_gray, unique_id, sky_sensitivity=sky_sensitivity)

    return {
        "type": "image",
        "input": input_path,
        "gray": gray_path,
        "color": color_path,
        "compare": compare_path,
        **spatial,
        "full_bg": layers["full_bg"],
        "background_layer": layers["background"],
        "middle_layer": layers["middle"],
        "foreground_layer": layers["foreground"],
        "no_sky_preview": layers["no_sky_preview"],
        "sky_mask": layers["sky_mask"],
    }
