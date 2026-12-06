# SmartTile Experimental Report
## Bandwidth-Efficient Traffic Video Analytics Using Adaptive Region-of-Interest Selection

## Abstract

SmartTile is a traffic-video analytics prototype that investigates motion-guided region-of-interest (ROI) selection for object detection. Each sampled frame is divided into a grid of tiles. Motion is estimated by comparing consecutive frames, and the tiles with the highest motion scores are selected for YOLO-based detection. The approach is compared with full-frame inference and uniform tile selection.

The evaluation focuses on detector-input pixel reduction, processing latency, throughput, and detection quality when verified ground-truth annotations are available. The system uses Python, OpenCV, and Ultralytics YOLO. Its outputs include annotated videos, experiment metrics, plots, and a dashboard. Conclusions should be based on actual measurements from the evaluated video and configuration.

**Keywords:** Traffic video analytics, adaptive ROI, motion estimation, object detection, YOLO.

---

## 1. Introduction

Traffic monitoring systems use video analytics to detect vehicles and other road users. A common approach applies an object detector to every complete frame. This can be computationally expensive, particularly for high-resolution or continuous video.

SmartTile explores whether processing selected regions can reduce the number of pixels supplied to an object detector while retaining useful detection capability. It uses motion as a lightweight signal to identify regions that may contain activity.

### 1.1 Problem Statement

Can motion-guided selection of image regions reduce detector-input pixel volume compared with full-frame object detection, while maintaining useful detection performance?

Reducing input pixels does not necessarily reduce processing time. Multiple crop-level detector calls may introduce overhead, so both input reduction and measured performance must be evaluated.

### 1.2 Objectives

- Load traffic videos and extract frames at a configurable interval.
- Divide frames into a configurable grid of tiles.
- Estimate motion between consecutive sampled frames.
- Select the top-K tiles using their motion scores.
- Apply YOLO to complete frames and selected tile crops.
- Compare full-frame, uniform-tile, and adaptive-ROI inference.
- Measure pixel reduction, latency, and throughput.
- Evaluate recall when verified ground-truth annotations are available.
- Visualize results through annotated videos, plots, and a dashboard.

---

## 2. System Design and Methodology

### 2.1 System Workflow

```text
Traffic Video
     |
Video Loading and Frame Sampling
     |
Frame Division into Tiles
     |
Motion Estimation and Tile Scoring
     |
Top-K ROI Selection
     |
YOLO Object Detection
     |
Coordinate Mapping and Duplicate Removal
     |
Metrics, Visualizations, and Dashboard
```

### 2.2 Motion Estimation and Tile Selection

Let $I_t(x,y)$ and $I_{t-1}(x,y)$ represent grayscale pixel values at location $(x,y)$ in the current and previous sampled frames.

The absolute frame difference is calculated as:

$$
D_t(x,y) = |I_t(x,y) - I_{t-1}(x,y)|
$$

A pixel is considered motion-active when its difference exceeds a predefined threshold $\tau$.

For each tile $T_i$, the motion score is calculated as the ratio of motion-active pixels to the total number of pixels in that tile:

$$
S_i =
\frac{\text{Number of motion-active pixels in } T_i}
{\text{Total number of pixels in } T_i}
$$

The motion score ranges from 0 to 1. A higher score indicates greater visual activity within the tile.

Tiles are ranked according to their motion scores, and the highest-scoring $K$ tiles are selected for object detection.

Motion indicates visual change, not semantic importance. For example, a moving shadow may receive a high score, while a stationary vehicle may receive a low score.

### 2.3 Object Detection

YOLO is applied to selected tile crops. Crop-level bounding boxes are translated into the original frame coordinate system. Non-maximum suppression (NMS) is used to reduce duplicate detections, particularly when crop margins overlap.

### 2.4 Approaches Compared

| Approach | Description |
|---|---|
| Full-frame | YOLO is applied to the complete frame. |
| Uniform tiles | YOLO is applied to a fixed set of spatially distributed tiles. |
| Adaptive ROI | YOLO is applied to the K tiles with the highest motion scores. |

Use the same video, evaluated frames, detector model, and confidence threshold wherever possible.

---

## 3. Experimental Setup

Complete the following table using the actual experiment configuration.

| Parameter | Details |
|---|---|
| Input video | [Filename/source] |
| Video resolution | [Width × height] |
| Frame rate | [FPS] |
| Evaluated frames | [ ] |
| Operating system/platform | [ ] |
| Python version | [ ] |
| OpenCV version | [ ] |
| Ultralytics/PyTorch version | [ ] |
| YOLO model | [ ] |
| Tile grid | [Rows × columns] |
| Selected tile budget (K) | [ ] |
| Motion threshold | [ ] |
| Confidence threshold | [ ] |
| Inference device | [CPU/GPU] |

### 3.1 Evaluation Metrics

**Detector-input pixel reduction**

The percentage of detector-input pixel reduction is calculated as:

$$
\text{Pixel Reduction (\%)} =
100 \times \left(1 -
\frac{P_{\text{method}}}{P_{\text{full}}}
\right)
$$

Here, $P_{\text{full}}$ represents the number of pixels supplied during full-frame inference, while $P_{\text{method}}$ represents the number of pixels supplied by the evaluated method.


This measures detector-input pixels; it does not directly measure network bandwidth or transmitted bytes.

**Processing latency**

$$
\text{Average Latency} =
\frac{\text{Total Measured Processing Time}}
{\text{Number of Evaluated Frames}}
$$


State whether timing includes detector inference only or also crop extraction, preprocessing, coordinate mapping, and NMS. Do not label detector-stage timing as end-to-end latency.

**Throughput**

$$
FPS =
\frac{\text{Number of Processed Frames}}
{\text{Elapsed Time (seconds)}}
$$

Specify whether FPS is based on detector-stage time or complete pipeline execution.

**Ground-truth recall (if annotations are available)**

$$
\text{Recall} =
\frac{TP}{TP+FN}
$$

Recall requires verified object annotations and a defined matching method, including class matching and an Intersection over Union (IoU) threshold. Detection counts alone are not recall. If annotations are unavailable, report recall as **Not evaluated**.

---

## 4. Results and Analysis

Enter values from the actual experiment summary CSV. Do not estimate or invent results.

| Method | Pixel reduction (%) | Latency (ms/frame) | FPS | Ground-truth recall |
|---|---:|---:|---:|---:|
| Full-frame YOLO | 0.00 | [ ] | [ ] | [ ] |
| Uniform tiles | [ ] | [ ] | [ ] | [ ] |
| Adaptive ROI | [ ] | [ ] | [ ] | [ ] |

### 4.1 Pixel Reduction

[Insert the pixel-reduction graph.]

Discuss which approach reduced detector-input pixels the most. Mention the effect of K and the first-frame bootstrap policy where relevant.

### 4.2 Latency and Throughput

[Insert latency and FPS graphs.]

Explain whether reducing detector-input pixels also reduced measured latency. Multiple crop-level detector calls may introduce overhead, so adaptive processing is not guaranteed to be faster than full-frame inference.

### 4.3 Detection Quality

[Insert a recall graph only if verified annotations were used.]

Discuss missed or correctly detected objects, stationary vehicles, crop-boundary effects, and duplicate detections. If no ground-truth annotations were used, state that recall was not evaluated. Do not substitute detection counts or agreement with full-frame YOLO for ground-truth recall.

---

## 5. Discussion and Limitations

The experiment compares processing strategies under the tested conditions. A reduction in detector-input pixels may be useful, but it does not automatically imply lower latency, energy consumption, or network bandwidth.

The main limitations are:

- **Stationary objects:** Objects with little movement may not be selected.
- **Environmental changes:** Shadows, reflections, camera shake, and lighting changes can produce misleading motion scores.
- **Inference overhead:** Running YOLO on multiple crops can add preprocessing and model-call overhead.
- **Dataset scope:** Results from a limited number of videos may not generalize to other cameras or traffic conditions.
- **Bandwidth measurement:** Actual network bandwidth requires measuring transmitted bytes, not only detector-input pixels.
- **Annotation quality:** Reliable recall depends on complete and accurate ground-truth labels.

---

## 6. Conclusion and Future Work

SmartTile implements a motion-guided ROI selection pipeline for traffic-video object detection. It divides frames into tiles, estimates motion, selects high-motion regions, and applies YOLO to selected crops. The prototype compares this strategy with full-frame and uniform-tile inference.

The final conclusion should be based on measured pixel reduction, latency, throughput, and—where valid annotations exist—detection recall. The report must distinguish detector-input pixel reduction from network bandwidth and detector-stage timing from end-to-end performance.

Future improvements may include temporal persistence for recently active regions, camera-motion compensation, object tracking, batched crop inference, evaluation on larger annotated datasets, and profiling on edge devices.

**Final finding:** [Summarize the actual results in two or three sentences. State whether the measurements support the research question and mention the most important limitation.]

---

## References

Add the actual sources used in the project:

1. Research papers on efficient video analytics and adaptive ROI selection.
2. The original TileClipper publication, if discussed.
3. Ultralytics YOLO documentation and the model reference.
4. OpenCV documentation.
5. The source and license of the input video or dataset.

Use a consistent citation style (such as IEEE) and cite sources in the relevant sections.
