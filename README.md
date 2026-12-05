# SmartTile : Setup and Video Processing

SmartTile Implements:
- Video loading and metadata inspection.
- Configurable frame extraction.
- 4 × 4 tile generation (configurable grid).
- Tile boundary and ID visualization.
- Unit tests for tile generation.

## 1. Requirements

- Python 3.10 or newer recommended.
- A short traffic video (MP4 recommended).
- macOS, Linux, or GitHub Codespaces.

## 2. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## 3. Add a video

Copy a traffic video to:

```text
data/input/traffic.mp4
```

Use a video you are permitted to use. The video is intentionally not bundled in this ZIP.

## 4. Run

From the SmartTile project root:

```bash
python -m src.main
```

Optional arguments:

```bash
python -m src.main --video data/input/traffic.mp4 --interval 15 --max-frames 20
```

- `--interval`: extract one frame every N source frames.
- `--max-frames`: maximum number of frames to extract.

Extracted frames are saved to `data/frames/`; tile visualizations are saved to `results/frames/`.

## 5. Run tests

```bash
python -m pytest tests/test_day1.py -v
```

The tests cover 4 × 4 tile count, tile dimensions, coordinates, odd image dimensions, invalid frames, and invalid grid settings.

## Project layout

```text
SmartTile/
├── data/
│   ├── input/
│   ├── frames/
│   └── annotations/
├── models/
├── src/
│   ├── video_loader.py
│   ├── tile_generator.py
│   ├── motion_analyzer.py
│   ├── roi_selector.py
│   └── main.py
├── experiments/
├── results/
│   ├── frames/
│   ├── videos/
│   └── graphs/
├── tests/
│   ├── test_day1.py
│   └── motion_analysis_test.py
├── requirements.txt
└── README.md
```

## Notes

- Ultralytics, Matplotlib, Pandas, and Streamlit are listed for later project days; Day 1 does not download YOLO weights or require a model.
- Do not commit large input videos, extracted frames, or model weights.
- This is the Day 1 implementation only. Motion scoring, adaptive ROI selection, YOLO inference, experiments, and dashboard functionality are planned for later days.


# SmartTile : Motion Analysis and Adaptive ROI Selection

Motion alayzer and adaptive ROI selection with frame differencing, per-tile motion scoring, top-K selection, and selected/rejected tile visualization.


Put your traffic video at `data/input/traffic.mp4`.

## Run

```bash
python -m src.main \
    --video data/input/traffic.mp4 \
    --interval 15 \
    --max-frames 20 \
```

Change tile budget or threshold:

```bash
python -m src.main --top-k 6 --rows 4 --cols 4 --pixel-threshold 25
```

Options: `--video`, `--interval`, `--max-frames`, `--rows`, `--cols`, `--top-k`, `--pixel-threshold`, `--frame-dir`, `--output-dir`.

## Outputs

- Extracted frames: `data/frames/`
- ROI overlays: `results/frames/`
- Green = selected; red = rejected. Labels show tile ID and motion score.

The first frame uses bootstrap mode and selects all tiles because there is no previous frame to compare. Subsequent frames select the top K tiles by motion score.

## Tests

```bash
python -m pytest tests -v
```

## Motion score

For each tile, the score is the fraction of pixels for which the absolute grayscale difference between consecutive sampled frames exceeds the configured pixel threshold. Scores range from 0 to 1. Gaussian blur is applied before differencing to reduce small pixel noise.

## Limitations

Motion is a proxy for relevance, not semantic understanding. Camera shake, shadows, weather, and lighting changes can cause false motion. YOLO inference, detection-quality evaluation, and transmission-size measurements are planned for Days 3 and 4.

Before rerunning with a different video or sampling interval, clear stale frames and ROI outputs:

```bash
rm -f data/frames/*.jpg
rm -f results/frames/*_roi.jpg
```


# SmartTile : YOLO Integration

This is a Day 3 **patch** for your working Day 2 SmartTile repository. It adds/replaces:
- `src/object_detector.py`
- `src/main.py`
- `tests/YOLO_integration_test.py`

Keep the Day 1/Day 2 files (`video_loader.py`, `tile_generator.py`,
`motion_analyzer.py`, `roi_selector.py`) and merge this patch into that project.

## Install

Activate your existing `.venv`, then:

```bash
pip install -r requirements.txt
```

Ensure `requirements.txt` includes `ultralytics`. The first model run may download
`yolo11n.pt`; internet access is required unless the weights are already cached.

## Run a short smoke test

```bash
python -m src.main --video data/input/traffic.mp4 --top-k 6 --max-frames 30
```

Run up to 150 frames:

```bash
python -m src.main --video data/input/traffic.mp4 --top-k 6 --max-frames 150
```

Run the complete video:

```bash
python -m src.main --video data/input/traffic.mp4 --top-k 6 --max-frames 0
```

Optional settings:

```bash
python -m src.main --video data/input/traffic.mp4 \
  --model yolo11n.pt --confidence 0.25 --top-k 6 \
  --rows 4 --cols 4 --pixel-threshold 25 --tile-margin 24 \
  --max-frames 30
```

## Outputs

- `results/videos/smarttile_full_frame_yolo.mp4`
- `results/videos/smarttile_adaptive_tiles_yolo.mp4`
- `results/day3_metrics.csv`

The full-frame video runs YOLO on each complete frame. The adaptive video runs
YOLO on the selected tile crops. Crop detections are translated back to the
coordinates of the original frame. A small crop margin reduces clipping at tile
boundaries, and class-aware non-maximum suppression removes duplicate boxes
from overlapping tile crops.

The first frame uses bootstrap mode and selects all tiles because no previous
frame is available for motion comparison.

## Tests

```bash
python -m pytest tests -v
```

The Day 3 tests validate coordinate translation and NMS without downloading
YOLO model weights.

## Important interpretation

The adaptive approach is not guaranteed to be faster: it may call YOLO multiple
times per frame, and tile crops may have less efficient inference overhead.
Day 4 will compare actual processing times and detection retention. The CSV
contains per-frame detection counts and timing measurements; it is not a
ground-truth accuracy evaluation.
