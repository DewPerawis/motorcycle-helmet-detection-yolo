"""
demo.py - Helmet Detection Web App (Gradio)

Web UI supporting 3 modes:
  Tab 1 - Image   : upload an image → detect helmet/head immediately
  Tab 2 - Video   : upload a video → process the full clip → download the result
  Tab 3 - Webcam  : realtime streaming from webcam through the browser

Usage:
  pip install -r requirements.txt
  python demo.py                       # uses the weights in runs/detect/
  python demo.py --model path/to/best.pt

The MODEL_PATH environment variable works the same way as --model.

  Then open your browser at http://localhost:7860
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CLASS_COLORS_BGR = {0: (0, 200, 80), 1: (0, 80, 220)}
CLASS_COLORS_RGB = {0: (80, 200, 0), 1: (220, 80, 0)}
CLASS_NAMES = {0: "helmet", 1: "head"}


def find_available_models(custom_path: str = "") -> dict[str, str]:
    """Map display names to weight files. A custom path replaces the search."""
    if custom_path:
        if not Path(custom_path).is_file():
            raise FileNotFoundError(f"Model weights not found: {custom_path}")
        return {f"Custom ({Path(custom_path).name})": custom_path}

    models = {}

    log_file = Path("experiment_log.json")
    if log_file.exists():
        try:
            with open(log_file, encoding="utf-8") as f:
                log = json.load(f)
            for r in log:
                wp = r.get("weights_path", "")
                if wp and Path(wp).exists():
                    m50 = r.get("metrics", {}).get("best_mAP50", 0)
                    label = f"{r['label']}  (mAP50={m50:.4f})"
                    models[label] = wp
        except Exception:
            pass

    for name, path in [
        ("Modified (YOLOv8m) ⭐ best", "runs/detect/modified_medium/weights/best.pt"),
        ("Modified (YOLOv8s)",          "runs/detect/modified_small/weights/best.pt"),
        ("Modified (YOLOv8n)",          "runs/detect/modified_nano/weights/best.pt"),
        ("Baseline (YOLOv8n)",          "runs/detect/helmet_detection/weights/best.pt"),
    ]:
        if Path(path).exists() and path not in models.values():
            models[name] = path

    if not models:
        raise FileNotFoundError(
            "No trained weights found in runs/detect/. Train a model first, "
            "or pass --model path/to/best.pt (or set MODEL_PATH)."
        )
    return models


def requested_model_path() -> str:
    path = os.environ.get("MODEL_PATH", "")
    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description="Helmet detection demo")
        parser.add_argument("--model", default=path, help="path to best.pt")
        path = parser.parse_args().model
    return path


# Look for weights before the slow imports, so a missing file is reported at once.
try:
    AVAILABLE_MODELS = find_available_models(requested_model_path())
except FileNotFoundError as error:
    sys.exit(f"[ERROR] {error}")
DEFAULT_MODEL = next(iter(AVAILABLE_MODELS.values()))

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

_model_cache: dict[str, YOLO] = {}


def get_model(path: str) -> YOLO:
    if path not in _model_cache:
        print(f"  [Loading] {path}")
        _model_cache[path] = YOLO(path)
    return _model_cache[path]


def draw_results(frame_bgr: np.ndarray, result, conf_thresh: float) -> tuple[np.ndarray, dict]:
    counts = {"helmet": 0, "head": 0, "total": 0}

    if result.boxes is None or len(result.boxes) == 0:
        return frame_bgr, counts

    for box in result.boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = f"{CLASS_NAMES.get(cls_id, cls_id)}  {conf:.2f}"
        color = CLASS_COLORS_BGR.get(cls_id, (180, 180, 180))

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame_bgr, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame_bgr, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        key = CLASS_NAMES.get(cls_id, "head")
        counts[key] = counts.get(key, 0) + 1
        counts["total"] += 1

    return frame_bgr, counts


def counts_to_stats(counts: dict, elapsed_ms: float = 0) -> str:
    helmet = counts.get("helmet", 0)
    head = counts.get("head", 0)
    total = helmet + head
    ratio = f"{helmet/total*100:.1f}%" if total > 0 else "–"
    lines = [
        f"🟢 Helmet  : **{helmet}**",
        f"🔴 Head    : **{head}**",
        f"📊 Total   : **{total}**",
        f"✅ Helmet% : **{ratio}**",
    ]
    if elapsed_ms > 0:
        lines.append(f"⚡ Speed   : **{elapsed_ms:.1f} ms**")
    return "\n".join(lines)


def detect_image(image: np.ndarray, model_label: str, conf: float) -> tuple:
    if image is None:
        return None, "⚠️ Please upload an image first"

    model_path = AVAILABLE_MODELS.get(model_label, DEFAULT_MODEL)
    model = get_model(model_path)

    t0 = time.perf_counter()
    results = model.predict(image, conf=conf, verbose=False)
    elapsed = (time.perf_counter() - t0) * 1000

    frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    annotated, counts = draw_results(frame_bgr, results[0], conf)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    return annotated_rgb, counts_to_stats(counts, elapsed)


def preprocess_video_upload(video_path: str) -> str:
    """Convert uploaded video to H.264 MP4 for browser preview."""
    if not video_path:
        return None

    out_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = out_file.name
    out_file.close()

    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-movflags", "+faststart",
                "-pix_fmt", "yuv420p",
                out_path,
            ],
            capture_output=True,
            timeout=120,
        )
        if proc.returncode == 0 and Path(out_path).stat().st_size > 0:
            print(f"  [Video] Converted to H.264: {out_path}")
            return out_path
        else:
            stderr = proc.stderr.decode(errors="ignore")
            print(f"  [Video] ffmpeg error: {stderr[-300:]}")
    except Exception as e:
        print(f"  [Video] Conversion failed: {e}")

    return video_path


def detect_video(video_path: str, model_label: str, conf: float,
                 progress=gr.Progress()) -> tuple:
    if not video_path:
        return None, "⚠️ Please upload a video first"

    model_path = AVAILABLE_MODELS.get(model_label, DEFAULT_MODEL)
    model = get_model(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "❌ Could not open the video"

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    out_file = tempfile.NamedTemporaryFile(suffix="_raw.mp4", delete=False)
    raw_path = out_file.name
    out_file.close()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_path, fourcc, fps_src, (w, h))

    total_counts = {"helmet": 0, "head": 0, "total": 0}
    frame_idx = 0
    t0 = time.perf_counter()

    for result in model.predict(
        source=video_path,
        conf=conf,
        stream=True,
        verbose=False,
    ):
        frame_bgr = result.orig_img.copy()
        annotated, counts = draw_results(frame_bgr, result, conf)

        for k in total_counts:
            total_counts[k] += counts.get(k, 0)

        writer.write(annotated)
        frame_idx += 1

        if total_frames > 0:
            progress(frame_idx / total_frames,
                     desc=f"Processing frame {frame_idx}/{total_frames}")

    writer.release()

    h264_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = h264_file.name
    h264_file.close()
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", raw_path,
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-movflags", "+faststart",
                "-pix_fmt", "yuv420p",
                out_path,
            ],
            capture_output=True,
            timeout=600,
        )
        if proc.returncode != 0 or not Path(out_path).exists():
            out_path = raw_path
        else:
            os.unlink(raw_path)
    except Exception:
        out_path = raw_path

    elapsed = time.perf_counter() - t0
    avg_count = {k: round(v / max(frame_idx, 1), 1)
                 for k, v in total_counts.items()}

    stats = (
        f"**Processed:** {frame_idx} frames in {elapsed:.1f}s\n\n"
        f"**Avg per frame:**\n"
        + counts_to_stats(avg_count)
        + f"\n\n**Total detections:**\n"
        + f"🟢 Helmet: {total_counts['helmet']}\n"
        + f"🔴 Head  : {total_counts['head']}"
    )
    return out_path, stats


def detect_webcam_frame(frame: np.ndarray, model_label: str, conf: float) -> tuple:
    if frame is None:
        return None, "Waiting for webcam input..."

    model_path = AVAILABLE_MODELS.get(model_label, DEFAULT_MODEL)
    model = get_model(model_path)

    t0 = time.perf_counter()
    results = model.predict(frame, conf=conf, verbose=False)
    elapsed = (time.perf_counter() - t0) * 1000

    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    annotated, counts = draw_results(frame_bgr, results[0], conf)

    fps_text = f"FPS: {1000/max(elapsed,1):.0f}  |  {elapsed:.0f}ms"
    cv2.putText(annotated, fps_text,
                (annotated.shape[1] - 200, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (100, 220, 255), 1, cv2.LINE_AA)

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return annotated_rgb, counts_to_stats(counts, elapsed)


CSS = """
h1 { text-align: center; }
.stats-box { font-size: 1.05em; line-height: 1.9; }
footer { display: none !important; }
"""


def build_model_selector():
    choices = list(AVAILABLE_MODELS.keys())
    default = choices[0] if choices else None
    return gr.Dropdown(
        choices=choices,
        value=default,
        label="🤖 Select Model",
        interactive=True,
    )


def build_conf_slider():
    return gr.Slider(
        minimum=0.1, maximum=0.9, value=0.25, step=0.05,
        label="Confidence Threshold",
    )


with gr.Blocks(title="🪖 Helmet Detection Demo") as app:

    gr.Markdown("""
# 🪖 Motorcycle Helmet Detection
### ITCS351 Computer Vision · Track B Demo
**Model:** YOLOv8  |  **Classes:** Helmet 🟢 · Head 🔴  |  **Dataset:** 764 images
""")

    with gr.Tab("📷 Image"):
        gr.Markdown("Upload an image to detect helmet/head")
        with gr.Row():
            with gr.Column(scale=5):
                img_input = gr.Image(
                    label="Input Image",
                    type="numpy",
                    sources=["upload", "clipboard"],
                )
            with gr.Column(scale=5):
                img_output = gr.Image(label="Detection Result", type="numpy")

        with gr.Row():
            img_model = build_model_selector()
            img_conf = build_conf_slider()

        img_btn = gr.Button("🔍 Detect", variant="primary")
        img_stats = gr.Markdown(elem_classes=["stats-box"])

        sample_imgs = [
            str(p) for p in Path("dataset/images").glob("*.jpg")
            if p.exists()
        ][:4]
        if sample_imgs:
            gr.Examples(examples=sample_imgs, inputs=img_input,
                        label="Sample images")

        img_btn.click(
            fn=detect_image,
            inputs=[img_input, img_model, img_conf],
            outputs=[img_output, img_stats],
        )
        # auto-detect on upload
        img_input.change(
            fn=detect_image,
            inputs=[img_input, img_model, img_conf],
            outputs=[img_output, img_stats],
        )

    with gr.Tab("🎬 Video"):
        gr.Markdown("Upload a video → process every frame → download the output")
        with gr.Row():
            with gr.Column(scale=5):
                vid_input = gr.Video(label="Input Video", format="mp4")
            with gr.Column(scale=5):
                vid_output = gr.Video(label="Detection Output")

        with gr.Row():
            vid_model = build_model_selector()
            vid_conf = build_conf_slider()

        vid_btn = gr.Button("▶️ Process Video", variant="primary")
        vid_stats = gr.Markdown(elem_classes=["stats-box"])

        gr.Markdown("> ⏳ Long videos may take a while — check the progress bar above")

        # convert to H.264 on upload so browser can preview
        vid_input.upload(
            fn=preprocess_video_upload,
            inputs=[vid_input],
            outputs=[vid_input],
        )

        vid_btn.click(
            fn=detect_video,
            inputs=[vid_input, vid_model, vid_conf],
            outputs=[vid_output, vid_stats],
        )

    with gr.Tab("📹 Webcam Realtime"):
        gr.Markdown(
            "Click **Start** to open the webcam — detection will run realtime on every frame\n\n"
            "> The browser will ask for camera permission — click Allow"
        )
        with gr.Row():
            with gr.Column(scale=5):
                cam_input = gr.Image(
                    label="Webcam Input",
                    sources=["webcam"],
                    streaming=True,
                    type="numpy",
                )
            with gr.Column(scale=5):
                cam_output = gr.Image(label="Detection Output", type="numpy")

        with gr.Row():
            cam_model = build_model_selector()
            cam_conf = build_conf_slider()

        cam_stats = gr.Markdown(
            "📊 Stats will appear here when the webcam starts",
            elem_classes=["stats-box"],
        )

        cam_input.stream(
            fn=detect_webcam_frame,
            inputs=[cam_input, cam_model, cam_conf],
            outputs=[cam_output, cam_stats],
        )

    gr.Markdown("""
---
**Best model:** Modified YOLOv8m · best validation mAP50 = **0.8667** · F1 = **0.8012**
**Hyperparameter modifications:** AdamW optimizer · lr=0.001 · cosine LR · MixUp augmentation
ITCS351 · Mahidol ICT · 2026
""")


if __name__ == "__main__":
    print(f"\n  Default model: {DEFAULT_MODEL}")
    print(f"  Available models: {len(AVAILABLE_MODELS)}")

    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=CSS,
    )
