from transformers import pipeline
import torch
from config import DEPTH_MODEL_NAME, SKY_MODEL_NAME

_depth_pipe = None
_sky_pipe = None

def get_device():
    return 0 if torch.cuda.is_available() else -1

def load_depth_model():
    global _depth_pipe
    if _depth_pipe is None:
        _depth_pipe = pipeline(
            task="depth-estimation",
            model=DEPTH_MODEL_NAME,
            device=get_device()
        )
    return _depth_pipe

def load_sky_model():
    global _sky_pipe
    if _sky_pipe is None:
        _sky_pipe = pipeline(
            task="image-segmentation",
            model=SKY_MODEL_NAME,
            device=get_device()
        )
    return _sky_pipe
