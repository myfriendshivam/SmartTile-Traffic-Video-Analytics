import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
from src.tile_generator import TileGenerator
from src.motion_analyzer import MotionAnalyzer
from src.roi_selector import ROISelector
from src.object_detector import ObjectDetector, draw_detections


def make_writer(path, fps, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not create output video: {path}")
    return writer


def main():
    parser = argparse.ArgumentParser(description="SmartTile Day 3 YOLO integration")
    parser.add_argument("--video", default="data/input/traffic.mp4")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--pixel-threshold", type=int, default=25)
    parser.add_argument("--tile-margin", type=int, default=24)
    parser.add_argument("--max-frames", type=int, default=150,
                        help="Maximum frames; 0 means entire video")
    parser.add_argument("--device", default=None, help="Optional: cpu or 0")
    parser.add_argument("--output-dir", default="results/videos")
    parser.add_argument("--metrics", default="results/day3_metrics.csv")
    args = parser.parse_args()

    if args.rows < 1 or args.cols < 1:
        parser.error("--rows and --cols must be positive")
    if not 1 <= args.top_k <= args.rows * args.cols:
        parser.error("--top-k must be between 1 and rows*cols")
    if args.max_frames < 0 or args.tile_margin < 0:
        parser.error("--max-frames and --tile-margin cannot be negative")

    video = Path(args.video)
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    outdir = Path(args.output_dir)
    full_path = outdir / "smarttile_full_frame_yolo.mp4"
    roi_path = outdir / "smarttile_adaptive_tiles_yolo.mp4"
    full_writer = make_writer(full_path, fps, width, height)
    roi_writer = make_writer(roi_path, fps, width, height)

    rows = []
    try:
        print(f"Loading {args.model}; first run may download its weights.")
        detector = ObjectDetector(args.model, args.confidence, args.device)
        tiler = TileGenerator(args.rows, args.cols)
        motion = MotionAnalyzer(args.pixel_threshold)
        selector = ROISelector(args.top_k)
        previous = None
        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and frame_index >= args.max_frames):
                break

            tiles = tiler.generate_tiles(frame)

            start = perf_counter()
            full_dets = detector.detect(frame)
            full_seconds = perf_counter() - start

            start = perf_counter()
            if previous is None:
                selected, rejected, _ = selector.select_all(tiles)
                mode = "BOOTSTRAP_ALL_TILES"
            else:
                scores = motion.calculate_scores(previous, frame, tiles)
                selected, rejected, _ = selector.select(tiles, scores)
                mode = "ADAPTIVE_TOP_K"
            roi_dets = detector.detect_selected_tiles(
                frame, selected, margin=args.tile_margin
            )
            roi_seconds = perf_counter() - start

            full_writer.write(draw_detections(frame, full_dets, (0, 255, 0)))
            roi_frame = draw_detections(frame, roi_dets, (255, 180, 0))
            cv2.putText(roi_frame,
                        f"{mode} | tiles {len(selected)}/{len(tiles)} | dets {len(roi_dets)}",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 180, 0), 2, cv2.LINE_AA)
            roi_writer.write(roi_frame)

            rows.append({
                "frame_index": frame_index,
                "mode": mode,
                "selected_tiles": len(selected),
                "total_tiles": len(tiles),
                "full_frame_detections": len(full_dets),
                "adaptive_tile_detections": len(roi_dets),
                "full_frame_inference_seconds": round(full_seconds, 6),
                "adaptive_pipeline_seconds": round(roi_seconds, 6),
            })
            if frame_index % 10 == 0:
                print(f"Frame {frame_index}: full={len(full_dets)}, "
                      f"adaptive={len(roi_dets)}, tiles={len(selected)}/{len(tiles)}")
            previous = frame
            frame_index += 1
    finally:
        cap.release()
        full_writer.release()
        roi_writer.release()

    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("\\nDAY 3 COMPLETE")
    print(f"Frames processed: {len(rows)}")
    print(f"Full-frame video: {full_path}")
    print(f"Adaptive-tile video: {roi_path}")
    print(f"Metrics CSV: {metrics_path}")
    if rows:
        print(f"Average full-frame time: "
              f"{sum(r['full_frame_inference_seconds'] for r in rows)/len(rows):.4f}s")
        print(f"Average adaptive time: "
              f"{sum(r['adaptive_pipeline_seconds'] for r in rows)/len(rows):.4f}s")
    print("Adaptive mode may not be faster; compare measured timings on your hardware.")


if __name__ == "__main__":
    main()
