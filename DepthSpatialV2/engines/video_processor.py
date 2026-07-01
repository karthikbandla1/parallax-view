import os
import uuid
import traceback
import cv2
import numpy as np
from PIL import Image
from config import VIDEO_FOLDER
from engines.depth_engine import estimate_depth
from engines.renderer import render_virtual_camera_frame

def blend_frames(previous_frame, current_frame, alpha=0.78):
    if previous_frame is None:
        return current_frame
    return ((alpha * current_frame.astype(np.float32)) + ((1 - alpha) * previous_frame.astype(np.float32))).astype(np.uint8)

def process_video(input_path, spatial_strength=22, sky_sensitivity=50, frame_step=6, max_width=640):
    unique_id = str(uuid.uuid4())
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise Exception("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 24

    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if ow > max_width:
        scale = max_width / ow
        out_w = max_width
        out_h = int(oh * scale)
    else:
        out_w, out_h = ow, oh

    if out_w % 2: out_w -= 1
    if out_h % 2: out_h -= 1

    temp_avi = os.path.join(VIDEO_FOLDER, unique_id + "_temp.avi")
    final_mp4 = os.path.join(VIDEO_FOLDER, unique_id + "_ios_style.mp4")

    writer = cv2.VideoWriter(temp_avi, cv2.VideoWriter_fourcc(*"XVID"), fps, (out_w, out_h))

    frame_index = 0
    last_depth = None
    last_written = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (out_w, out_h))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).convert("RGB")

        if frame_index % frame_step == 0 or last_depth is None:
            last_depth = estimate_depth(pil)

        t = frame_index / max(1, total_frames - 1)

        rendered = render_virtual_camera_frame(
            pil,
            last_depth,
            time_value=t,
            motion_strength=spatial_strength,
            sky_sensitivity=sky_sensitivity
        )

        rendered_rgb = np.array(rendered.convert("RGB"))
        final_rgb = blend_frames(last_written, rendered_rgb, alpha=0.78)
        last_written = final_rgb

        writer.write(cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
        frame_index += 1

    cap.release()
    writer.release()

    try:
        try:
            from moviepy import VideoFileClip
        except Exception:
            from moviepy.editor import VideoFileClip

        clip = VideoFileClip(temp_avi)
        original = VideoFileClip(input_path)

        if original.audio is not None:
            clip = clip.with_audio(original.audio)

        clip.write_videofile(
            final_mp4,
            codec="libx264",
            audio_codec="aac",
            fps=fps,
            logger=None
        )

        clip.close()
        original.close()

        if os.path.exists(temp_avi):
            os.remove(temp_avi)

        return final_mp4
    except Exception:
        traceback.print_exc()
        return temp_avi
