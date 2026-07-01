import os
import uuid
import traceback
from flask import Flask, request, send_file, render_template
from config import UPLOAD_FOLDER, OUTPUT_FOLDER, LAYER_FOLDER, VIDEO_FOLDER, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from engines.image_processor import process_image
from engines.video_processor import process_video

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        try:
            uploaded = request.files.get("file")
            if not uploaded or uploaded.filename.strip() == "":
                error = "Please upload an image or video."
                return render_template("index.html", result=result, error=error)

            ext = os.path.splitext(uploaded.filename)[1].lower()
            unique_id = str(uuid.uuid4())
            input_path = os.path.join(UPLOAD_FOLDER, unique_id + ext)
            uploaded.save(input_path)

            spatial_strength = int(request.form.get("spatial_strength", 22))
            sky_sensitivity = int(request.form.get("sky_sensitivity", 50))
            frame_step = int(request.form.get("frame_step", 6))

            spatial_strength = max(5, min(80, spatial_strength))
            sky_sensitivity = max(1, min(100, sky_sensitivity))
            frame_step = max(1, min(15, frame_step))

            if ext in IMAGE_EXTENSIONS:
                result = process_image(input_path, spatial_strength, sky_sensitivity)
            elif ext in VIDEO_EXTENSIONS:
                output_video = process_video(input_path, spatial_strength, sky_sensitivity, frame_step)
                result = {"type": "video", "video_output": output_video}
            else:
                error = "Unsupported file type."

        except Exception:
            traceback.print_exc()
            error = "Something went wrong. Check the terminal for details."

    return render_template("index.html", result=result, error=error)

@app.route("/download/<path:filename>")
def download(filename):
    for folder in [OUTPUT_FOLDER, VIDEO_FOLDER, LAYER_FOLDER, UPLOAD_FOLDER]:
        candidate = os.path.join(folder, filename)
        if os.path.exists(candidate):
            return send_file(candidate, as_attachment=True)
    return "File not found", 404

if __name__ == "__main__":
    app.run(debug=True)
