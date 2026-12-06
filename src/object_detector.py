import cv2
from ultralytics import YOLO


def translate_box_to_frame(box, offset_x, offset_y):
    x1, y1, x2, y2 = box
    return [float(x1 + offset_x), float(y1 + offset_y),
            float(x2 + offset_x), float(y2 + offset_y)]


def calculate_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def non_max_suppression(detections, iou_threshold=0.5):
    kept = []
    for class_id in sorted({int(d["class_id"]) for d in detections}):
        candidates = [d for d in detections if int(d["class_id"]) == class_id]
        candidates.sort(key=lambda d: float(d["confidence"]), reverse=True)
        while candidates:
            best = candidates.pop(0)
            kept.append(best)
            candidates = [d for d in candidates
                          if calculate_iou(best["box"], d["box"]) < iou_threshold]
    return sorted(kept, key=lambda d: float(d["confidence"]), reverse=True)


class ObjectDetector:
    def __init__(self, model_name="yolo11n.pt", confidence=0.25, device=None):
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        self.model = YOLO(model_name)
        self.names = self.model.names
        self.confidence = confidence
        self.device = device

    def detect(self, image):
        if image is None or image.size == 0:
            raise ValueError("Cannot detect objects in an empty image")
        results = self.model.predict(source=image, conf=self.confidence,
                                     device=self.device, verbose=False)
        detections = []
        if not results or results[0].boxes is None:
            return detections
        for box in results[0].boxes:
            coords = box.xyxy[0].cpu().tolist()
            class_id = int(box.cls[0].item())
            detections.append({
                "box": [float(v) for v in coords],
                "confidence": float(box.conf[0].item()),
                "class_id": class_id,
                "label": str(self.names.get(class_id, class_id)),
            })
        return detections

    def detect_selected_tiles(self, frame, selected_tiles, margin=24, iou_threshold=0.5):
        if margin < 0:
            raise ValueError("margin must be >= 0")
        height, width = frame.shape[:2]
        combined = []
        for tile in selected_tiles:
            x1 = max(0, int(tile["x1"]) - margin)
            y1 = max(0, int(tile["y1"]) - margin)
            x2 = min(width, int(tile["x2"]) + margin)
            y2 = min(height, int(tile["y2"]) + margin)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            for item in self.detect(crop):
                item = dict(item)
                item["box"] = translate_box_to_frame(item["box"], x1, y1)
                item["source_tile"] = int(tile["tile_id"])
                combined.append(item)
        return non_max_suppression(combined, iou_threshold)


def draw_detections(frame, detections, color=(0, 255, 0)):
    output = frame.copy()
    height, width = output.shape[:2]
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        x1 = max(0, min(width - 1, round(x1)))
        x2 = max(0, min(width - 1, round(x2)))
        y1 = max(0, min(height - 1, round(y1)))
        y2 = max(0, min(height - 1, round(y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        label = f'{item["label"]} {item["confidence"]:.2f}'
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, label, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return output
