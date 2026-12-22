"""
predict.py — Helmet Detection Inference

Usage:
  python predict.py --mode image --source path/to/image.jpg
  python predict.py --mode image --source path/to/images_folder/
  python predict.py --mode video --source path/to/video.mp4
  python predict.py --mode webcam
  python predict.py --mode webcam --camera 1

Options:
  --model   path to best.pt (default: auto-detect from experiment_log.json)
  --conf    confidence threshold (default: 0.25)
  --iou     IOU threshold for NMS (default: 0.45)
  --imgsz   inference image size (default: 640)
  --save    save output (default: True for image/video, False for webcam)
  --output  output folder (default: runs/detect/predict_demo/)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

CLASS_COLORS = {
    0: (0, 200, 80),  # helmet → green
    1: (0, 80, 220),  # head   → blue/red
}
CLASS_NAMES = {0: "helmet", 1: "head"}


def find_best_model() -> str:
    log_file = Path("experiment_log.json")
    if log_file.exists():
        try:
            with open(log_file, encoding="utf-8") as f:
                log = json.load(f)
            candidates = [
                r for r in log
                if r.get("metrics", {}).get("best_mAP50")
                and Path(r.get("weights_path", "")).exists()
            ]
            if candidates:
                best = max(candidates, key=lambda r: r["metrics"]["best_mAP50"])
                print(f"  [Auto] Best model: {best['label']} "
                      f"(mAP50={best['metrics']['best_mAP50']:.4f})")
                return best["weights_path"]
        except Exception:
            pass

    for fallback in [
        "runs/detect/modified_medium/weights/best.pt",
        "runs/detect/modified_small/weights/best.pt",
        "runs/detect/modified_nano/weights/best.pt",
        "runs/detect/helmet_detection/weights/best.pt",
    ]:
        if Path(fallback).exists():
            print(f"  [Auto] Using fallback: {fallback}")
            return fallback

    return ""


def draw_boxes(frame, results, conf_threshold: float = 0.0):
    counts = {}
    if not results or results[0].boxes is None:
        return frame, counts

    boxes = results[0].boxes
    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = f"{CLASS_NAMES.get(cls_id, cls_id)} {conf:.2f}"
        color = CLASS_COLORS.get(cls_id, (200, 200, 200))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)

        counts[cls_id] = counts.get(cls_id, 0) + 1

    return frame, counts


def draw_overlay(frame, counts: dict, fps: float = 0.0, mode: str = ""):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (220, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    helmet_n = counts.get(0, 0)
    head_n = counts.get(1, 0)
    total = helmet_n + head_n
    pct = f"{helmet_n/total*100:.0f}%" if total > 0 else "–"

    lines = [
        f"Helmet : {helmet_n}",
        f"Head   : {head_n}",
        f"Ratio  : {pct}",
    ]
    if fps > 0:
        lines.append(f"FPS    : {fps:.1f}")

    for i, text in enumerate(lines):
        cv2.putText(frame, text, (8, 22 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 255, 200), 1, cv2.LINE_AA)

    cv2.putText(frame, f"[{mode.upper()}]", (w - 100, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 1,
                cv2.LINE_AA)
    return frame


def run_image(model: YOLO, source: str, args):
    print(f"\n[IMAGE] Source: {source}")

    out_dir = Path(args.output) / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=args.save,
        save_dir=str(out_dir) if args.save else None,
        verbose=False,
    )

    print(f"\n  {'File':<30} {'Helmet':>8} {'Head':>6} {'Total':>7}")
    print("  " + "─" * 55)
    for r in results:
        boxes = r.boxes
        helmet = int((boxes.cls == 0).sum()) if boxes else 0
        head = int((boxes.cls == 1).sum()) if boxes else 0
        name = Path(r.path).name if r.path else "unknown"
        print(f"  {name:<30} {helmet:>8} {head:>6} {helmet+head:>7}")

    if args.save:
        print(f"\n  Saved → {out_dir}/")
    print()


def run_video(model: YOLO, source: str, args):
    print(f"\n[VIDEO] Source: {source}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {source}")
        sys.exit(1)

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_dir = Path(args.output) / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source).stem
    out_path = out_dir / f"{stem}_detected.mp4"

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_src, (w, h))

    print(f"  Resolution: {w}×{h}  |  FPS: {fps_src:.1f}  |  Frames: {total_frames}")
    print("  Press Q to stop early\n")

    frame_count = 0
    total_helmet = total_head = 0
    t0 = time.time()

    for result in model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        stream=True,
        verbose=False,
    ):
        frame = result.orig_img.copy()
        frame, counts = draw_boxes(frame, [result])
        total_helmet += counts.get(0, 0)
        total_head += counts.get(1, 0)

        elapsed = time.time() - t0
        fps_cur = (frame_count + 1) / elapsed if elapsed > 0 else 0

        frame = draw_overlay(frame, counts, fps_cur, "VIDEO")
        frame_count += 1

        if frame_count % 30 == 0 or frame_count == 1:
            pct = frame_count / total_frames * 100 if total_frames > 0 else 0
            print(f"  Frame {frame_count:>5}/{total_frames}  ({pct:>5.1f}%)  FPS: {fps_cur:>5.1f}", end="\r")

        if writer:
            writer.write(frame)

        cv2.imshow("Helmet Detection — Video (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n  [Stopped by user]")
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - t0
    print(f"\n\n  Done — {frame_count} frames in {elapsed:.1f}s ({frame_count/elapsed:.1f} FPS avg)")
    print(f"  Helmet detections: {total_helmet}")
    print(f"  Head detections  : {total_head}")
    if args.save:
        print(f"  Saved → {out_path}")
    print()


def run_webcam(model: YOLO, camera_id: int, args):
    print(f"\n[WEBCAM] Camera ID: {camera_id}")
    print("  Press Q to quit  |  S to save snapshot\n")

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_id}")
        print("  Try --camera 0 or --camera 1")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    snap_dir = Path(args.output) / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    fps_buf = []
    fps_disp = 0.0

    print("  Starting webcam...")

    while True:
        t_frame = time.time()

        ret, frame = cap.read()
        if not ret:
            print("[WARN] Cannot read frame, retrying...")
            time.sleep(0.05)
            continue

        results = model.predict(
            source=frame,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            verbose=False,
        )

        frame, counts = draw_boxes(frame, results)
        frame = draw_overlay(frame, counts, fps_disp, "WEBCAM")

        fps_buf.append(1.0 / max(time.time() - t_frame, 1e-6))
        if len(fps_buf) > 15:
            fps_buf.pop(0)
        fps_disp = sum(fps_buf) / len(fps_buf)

        cv2.imshow("Helmet Detection — Realtime (Q=quit, S=snapshot)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("\n  [Stopped]")
            break
        elif key == ord("s"):
            snap_path = snap_dir / f"snapshot_{int(time.time())}.jpg"
            cv2.imwrite(str(snap_path), frame)
            print(f"  [Snapshot] → {snap_path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"  Snapshots folder: {snap_dir}/\n")


def parse_args():
    p = argparse.ArgumentParser(
        description="Helmet Detection — Image / Video / Webcam",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py --mode image  --source photo.jpg
  python predict.py --mode image  --source images/
  python predict.py --mode video  --source ride.mp4
  python predict.py --mode webcam
  python predict.py --mode webcam --camera 1 --conf 0.4
        """,
    )
    p.add_argument("--mode", choices=["image", "video", "webcam"],
                   required=True, help="Detection mode")
    p.add_argument("--source", default="",
                   help="Path to image / video (not needed for webcam)")
    p.add_argument("--model", default="",
                   help="Path to best.pt (default: auto-detect from log)")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold (default: 0.25)")
    p.add_argument("--iou", type=float, default=0.45,
                   help="IOU threshold (default: 0.45)")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Inference image size (default: 640)")
    p.add_argument("--camera", type=int, default=0,
                   help="Webcam device ID (default: 0)")
    p.add_argument("--no-save", dest="save", action="store_false",
                   help="Do not save output")
    p.add_argument("--output", default="runs/detect/predict_demo",
                   help="Output folder (default: runs/detect/predict_demo/)")
    p.set_defaults(save=True)
    return p.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 55)
    print("  Helmet Detection — Inference")
    print("=" * 55)

    model_path = args.model or find_best_model()
    if not model_path or not Path(model_path).exists():
        print(f"\n[ERROR] Model weights not found: '{model_path}'")
        print("  Specify with --model path/to/best.pt")
        sys.exit(1)

    print(f"\n  Model  : {model_path}")
    print(f"  Conf   : {args.conf}")
    print(f"  IOU    : {args.iou}")
    print(f"  Mode   : {args.mode.upper()}")

    model = YOLO(model_path)

    if args.mode == "image":
        if not args.source:
            print("[ERROR] --source required for image mode")
            sys.exit(1)
        run_image(model, args.source, args)

    elif args.mode == "video":
        if not args.source:
            print("[ERROR] --source required for video mode")
            sys.exit(1)
        run_video(model, args.source, args)

    elif args.mode == "webcam":
        run_webcam(model, args.camera, args)


if __name__ == "__main__":
    main()
