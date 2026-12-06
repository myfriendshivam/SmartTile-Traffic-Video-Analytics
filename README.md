# SmartTile
## Motion-Guided Adaptive Region-of-Interest Selection for Traffic Video Analytics

SmartTile is a prototype for traffic-video analytics that investigates whether motion-guided region selection can reduce the number of pixels supplied to an object detector while retaining useful detection capability.

The system processes sampled video frames, divides each frame into a configurable grid, estimates motion between consecutive frames, and selects high-motion tiles for YOLO-based object detection. It also supports comparisons between full-frame inference, uniform tile selection, and adaptive ROI selection.

The project includes video processing, motion analysis, object detection, experimental evaluation, visual outputs, and a Streamlit dashboard.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [System Architecture](#3-system-architecture)
4. [Methodology](#4-methodology)
5. [Experimental Approaches](#5-experimental-approaches)
6. [Evaluation Metrics](#6-evaluation-metrics)
7. [Technology Stack](#7-technology-stack)
8. [Repository Structure](#8-repository-structure)
9. [Requirements](#9-requirements)
10. [Installation](#10-installation)
11. [Input Video](#11-input-video)
12. [Running the Application](#12-running-the-application)
13. [Running Experiments](#13-running-experiments)
14. [Ground-Truth Annotations](#14-ground-truth-annotations)
15. [Dashboard](#15-dashboard)
16. [Testing](#16-testing)
17. [Output Files](#17-output-files)
18. [Limitations](#18-limitations)
19. [Reproducibility](#19-reproducibility)

---

## 1. Project Overview

Conventional video analytics often applies an object detector to every complete frame. For high-resolution or continuous traffic video, this can require substantial computation, including on regions with little visible activity.

SmartTile explores an alternative approach: use motion information to identify regions that may contain activity and prioritize those regions for object detection.

**Research question:** Can motion-guided tile selection reduce detector-input pixel volume compared with full-frame inference while retaining useful object-detection capability?

A reduction in detector-input pixels does not necessarily imply lower latency, energy consumption, or network bandwidth. These outcomes must be measured independently.

## 2. Objectives

- Load traffic videos and inspect video metadata.
- Extract frames at a configurable sampling interval.
- Divide frames into a configurable grid of tiles.
- Estimate motion between consecutive sampled frames.
- Calculate per-tile motion scores and select the top-K tiles.
- Visualize selected and rejected regions.
- Apply YOLO to full frames and selected tile crops.
- Map crop-level detections to original-frame coordinates.
- Suppress duplicate detections using non-maximum suppression.
- Compare full-frame, uniform-tile, and adaptive-ROI inference.
- Evaluate detector-input pixel reduction, latency, throughput, and detection quality when annotations are available.
- Present experiment outputs through CSV files, plots, annotated videos, and a dashboard.

## 3. System Architecture

The SmartTile pipeline consists of the following components:

```text
                 Traffic Video
                       |
                       v
            Video Loading and Metadata
                       |
                       v
                 Frame Sampling
                       |
                       v
             Frame / Tile Generation
                       |
                       v
               Motion Estimation
                       |
                       v
             Per-Tile Motion Scoring
                       |
                       v
              Top-K ROI Selection
                       |
                       v
              YOLO Object Detection
                       |
                       v
       Coordinate Mapping and Duplicate Removal
                       |
                       v
             Experiment Evaluation
                       |
                       v
          CSV Results, Plots and Dashboard
```

### Main components

| Component | Responsibility |
|---|---|
| `video_loader.py` | Loads video files and reads metadata. |
| `tile_generator.py` | Divides frames into a configurable tile grid. |
| `motion_analyzer.py` | Computes frame differences and tile-level motion scores. |
| `roi_selector.py` | Ranks tiles and selects the top-K regions. |
| `object_detector.py` | Integrates YOLO for object detection. |
| `evaluator.py` | Evaluates and compares inference approaches. |
| `main.py` | Runs the primary video-processing pipeline. |
| `run.py` | Runs the experiment/evaluation workflow. |
| `dashboard/app.py` | Displays generated videos, metrics, and plots. |

## 4. Methodology

### 4.1 Frame Sampling and Tile Generation

The input video is loaded using OpenCV. Frames are extracted at a configurable interval and divided into a grid. The default example uses a 4 × 4 grid, producing 16 tiles per frame.

The grid dimensions can be changed through command-line arguments.

### 4.2 Motion Estimation

Let \(I_t(x,y)\) and \(I_{t-1}(x,y)\) represent grayscale pixel values in the current and previous sampled frames. The absolute frame difference is:

$$
D_t(x,y)=|I_t(x,y)-I_{t-1}(x,y)|
$$

A pixel is considered motion-active when its difference exceeds the configured threshold \(\tau\).

For tile \(T_i\), the motion score is:

$$
S_i =
\frac{\text{Number of motion-active pixels in }T_i}
     {\text{Total number of pixels in }T_i}
$$

Tiles are ranked by motion score, and the highest-scoring K tiles are selected.

**First-frame handling:** The first frame uses a bootstrap policy that selects all tiles because no previous frame is available for motion comparison. Subsequent frames use motion-based selection.

### 4.3 Object Detection and Coordinate Mapping

YOLO is applied to the selected tile crops. Since crop detections are initially expressed in crop-local coordinates, their bounding boxes are translated into the original frame coordinate system.

A crop margin can reduce clipping near tile boundaries. When crops overlap, class-aware non-maximum suppression is used to reduce duplicate detections.

## 5. Experimental Approaches

SmartTile compares three inference strategies:

| Strategy | Description |
|---|---|
| **Full-frame** | YOLO is applied once to each complete frame. |
| **Uniform tiles** | YOLO is applied to a fixed set of spatially distributed tiles. |
| **Adaptive ROI** | YOLO is applied to the K tiles with the highest motion scores. |

The same input video, evaluated frames, detector weights, and confidence threshold should be used wherever possible. Any differences in experimental settings should be documented.

## 6. Evaluation Metrics

### 6.1 Detector-Input Pixel Reduction

$$
\text{Pixel Reduction (\%)} =
100 \times \left(
1-\frac{P_{\text{method}}}{P_{\text{full}}}
\right)
$$

Where:
- $P_{\text{full}}$ is the number of pixels supplied to the detector during full-frame inference.
- $P_{\text{method}}$ is the number of pixels supplied by the evaluated approach.

Crop margins and overlapping crop areas should be included consistently and documented. This metric measures detector-input pixel volume; it is not a direct measurement of network bandwidth or transmitted bytes.

### 6.2 Processing Latency

$$
\text{Average Latency} =
\frac{\text{Total Measured Processing Time}}
     {\text{Number of Evaluated Frames}}
$$

The timing scope must be stated. Specify whether it includes detector inference only or also crop extraction, preprocessing, coordinate mapping, and NMS. Do not describe detector-stage latency as end-to-end latency.

### 6.3 Throughput

$$
FPS =
\frac{\text{Number of Processed Frames}}
     {\text{Elapsed Time (seconds)}}
$$

State whether FPS is calculated from detector-stage time or complete pipeline execution.

### 6.4 Ground-Truth Recall

When verified ground-truth annotations are available:

$$
\text{Recall}=\frac{TP}{TP+FN}
$$

Where:
- \(TP\) represents true positives.
- \(FN\) represents false negatives.

Recall requires complete and verified annotations and a defined matching policy, including class matching and an Intersection over Union (IoU) threshold. Detection counts alone are not recall. If annotations are unavailable, report recall as **Not evaluated**.

## 7. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| OpenCV | Video loading, frame extraction, and image processing |
| NumPy | Numerical operations |
| Ultralytics YOLO | Object detection |
| Pandas | Experiment data and CSV handling |
| Matplotlib | Metric visualization |
| Streamlit | Interactive dashboard |
| Pytest | Unit and integration testing |

## 8. Repository Structure

The following structure reflects the modules and directories described in the project documentation. Optional files may be absent in a particular checkout.

## Project layout

```text
SmartTile/
├── data/
│   ├── input/
│   │    └── traffic.mp4 (upload file)
│   ├── frames/
│   └── annotations.csv
├── models/
├── src/
│   ├── __init__.py
│   ├── video_loader.py
│   ├── tile_generator.py
│   ├── motion_analyzer.py
│   ├── roi_selector.py
│   ├── object_detector.py
│   ├── evaluator.py
│   ├── run.py
│   └── main.py
├── experiments/
├── results/
│   ├── frames/
│   ├── videos/
│   └── graphs/
├── tests/
│   ├── test_day1.py
│   ├── YOLO_integration_test.py
│   ├── evaluator_test.py
│   └── motion_analysis_test.py
├── .gitignore
├── requirements.txt
├── experimental_report.py
└── README.md
```

## 9. Requirements

- Python 3.10 or newer is recommended, subject to compatibility with the installed PyTorch and Ultralytics versions.
- macOS, Linux, or GitHub Codespaces.
- A traffic video in MP4 format (recommended).
- Internet access for the first YOLO model-weight download, unless the weights are already available locally.

## 10. Installation

Run the following commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For headless Linux/Codespaces environments, if OpenCV reports a missing shared library such as `libGL.so.1`, use the headless package:

```bash
pip uninstall -y opencv-python
pip install opencv-python-headless
```

Do not install `opencv-python` and `opencv-python-headless` together in the same environment. Ensure `requirements.txt` reflects the package being used.

The first YOLO inference may download `yolo11n.pt`. Internet access is required unless the weights are already cached.

## 11. Input Video

Place the traffic video at:

```text
data/input/traffic.mp4
```

Use a video that you are permitted to process. The input video is not included in the source package. Avoid committing large videos, extracted frames, or model weights to version control.

## 12. Running the Application

### 12.1 Frame Extraction and ROI Visualization

```bash
python -m src.main \
  --video data/input/traffic.mp4 \
  --interval 15 \
  --max-frames 20
```

### 12.2 YOLO-Based Processing

Run a short test:

```bash
python -m src.main \
  --video data/input/traffic.mp4 \
  --top-k 6 \
  --max-frames 30
```

Run a larger sample:

```bash
python -m src.main \
  --video data/input/traffic.mp4 \
  --top-k 6 \
  --max-frames 150
```

Run the complete video, if supported:

```bash
python -m src.main \
  --video data/input/traffic.mp4 \
  --top-k 6 \
  --max-frames 0
```

Optional configuration:

```bash
python -m src.main \
  --video data/input/traffic.mp4 \
  --model yolo11n.pt \
  --confidence 0.25 \
  --top-k 6 \
  --rows 4 \
  --cols 4 \
  --pixel-threshold 25 \
  --tile-margin 24 \
  --max-frames 30
```

Use `python -m src.main --help` to confirm the options supported by the current version.

## 13. Running Experiments

The experiment runner documented for this project is `src.run`:

```bash
python -m src.run \
  --video data/input/traffic.mp4 \
  --top-k 6 \
  --max-frames 10
```

For a larger evaluation:

```bash
python -m src.run \
  --video data/input/traffic.mp4 \
  --top-k 6 \
  --max-frames 150
```

For the complete video, if supported:

```bash
python -m src.run \
  --video data/input/traffic.mp4 \
  --top-k 6 \
  --max-frames 0
```

Check available arguments before running:

```bash
python -m src.run --help
```

## 14. Ground-Truth Annotations

Ground-truth recall requires manually verified or otherwise trustworthy annotations. Create `data/annotations.csv` expected CSV format is:

```csv
frame_index,x1,y1,x2,y2,class_name
0,100,200,180,280,car
0,300,120,360,220,motorcycle
15,90,190,170,270,bus
```

The example rows are illustrative only and must be replaced with actual annotations.

- `frame_index` uses zero-based decoded-video frame indices.
- Bounding-box coordinates are in original full-frame pixels.
- Use one row per object.
- Annotate all objects in every frame included in the recall calculation.
- Class names must match the detector labels.

If supported by the installed experiment runner:

```bash
python -m src.run \
  --video data/input/traffic.mp4 \
  --annotations data/annotations.csv \
  --top-k 6 \
  --max-frames 0
```

Without verified annotations, recall must remain unreported. Comparing adaptive detections with full-frame YOLO outputs may be described as detection retention, not ground-truth recall.

## 15. Dashboard

Install the dashboard dependencies:

```bash
pip install streamlit pandas matplotlib
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

Open the URL printed by Streamlit (usually `http://localhost:8501`). In GitHub Codespaces, open the forwarded port 8501 from the Ports panel.

The dashboard displays generated videos, CSV metrics, and plots. It does not perform object detection unless that functionality has explicitly been implemented.

## 16. Testing

Run the complete test suite:

```bash
python -m pytest tests -v
```

Run a specific test file:

```bash
python -m pytest tests/test_day1.py -v
```

The project tests cover tile generation, motion analysis, detector integration, and evaluation behavior, depending on the test files present in the repository.

## 17. Output Files

The pipeline may generate the following outputs, depending on the enabled modules and current configuration:

| Output | Description |
|---|---|
| `data/frames/` | Extracted or sampled frames |
| `results/frames/` | Tile boundaries and ROI overlays |
| `results/videos/smarttile_full_frame_yolo.mp4` | Full-frame YOLO output |
| `results/videos/smarttile_adaptive_tiles_yolo.mp4` | Adaptive-tile YOLO output |
| `results/metrics.csv` | Detection and timing information |
| `results/per_frame_metrics.csv` | Per-frame evaluation metrics |
| `results/summary.csv` | Aggregated comparison metrics |
| `results/data_reduction.png` | Pixel-reduction plot |
| `results/latency.png` | Latency plot |
| `results/fps.png` | Throughput plot |
| `results/recall.png` | Recall plot, only when annotations are supplied |

Use the exact filenames produced by your current implementation when preparing the experimental report.

## 18. Limitations

- Motion is a proxy for visual activity, not semantic understanding.
- Stationary or slow-moving objects may receive low motion scores and may be missed.
- Camera shake, shadows, reflections, weather, and illumination changes can create false motion.
- Multiple crop-level YOLO calls may increase latency despite reducing detector-input pixels.
- Crop margins and overlapping crops may increase the total number of pixels supplied to the detector.
- Detector-input pixel reduction is not equivalent to network bandwidth reduction.
- Ground-truth recall requires complete, verified annotations.
- Results from a limited video set may not generalize to other traffic environments.

## 19. Reproducibility

For every reported experiment, record:

- Input video source, resolution, frame rate, and duration.
- Number and indices of evaluated frames.
- Python, OpenCV, PyTorch, and Ultralytics versions.
- CPU/GPU and execution environment.
- YOLO model and weight version.
- Grid dimensions, K, motion threshold, and crop margin.
- Confidence and NMS IoU thresholds.
- Exact timing scope and FPS calculation.
- Annotation source and matching policy, if recall is reported.
- Experiment command and generated CSV/plot files.

Use actual experiment outputs in the report. Do not claim improved latency, recall, or bandwidth unless the corresponding measurement supports the claim.

For the detailed experimental methodology and findings, see `docs/experimental_report.md`.
