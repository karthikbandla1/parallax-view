import os

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/outputs"
LAYER_FOLDER = "static/layers"
VIDEO_FOLDER = "static/videos"

for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, LAYER_FOLDER, VIDEO_FOLDER]:
    os.makedirs(folder, exist_ok=True)

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]
VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"]

DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
SKY_MODEL_NAME = "facebook/maskformer-swin-tiny-ade"
