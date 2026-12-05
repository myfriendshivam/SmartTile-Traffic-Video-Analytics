from src.object_detector import (
    translate_box_to_frame, calculate_iou, non_max_suppression
)


def test_coordinate_translation():
    assert translate_box_to_frame([10, 20, 50, 80], 100, 200) == [
        110.0, 220.0, 150.0, 280.0
    ]


def test_iou_identical_boxes():
    assert calculate_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0


def test_iou_disjoint_boxes():
    assert calculate_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_nms_removes_duplicate_same_class_boxes():
    detections = [
        {"box": [0, 0, 100, 100], "confidence": .9, "class_id": 2, "label": "car"},
        {"box": [5, 5, 95, 95], "confidence": .7, "class_id": 2, "label": "car"},
    ]
    kept = non_max_suppression(detections, .5)
    assert len(kept) == 1
    assert kept[0]["confidence"] == .9


def test_nms_keeps_different_classes():
    detections = [
        {"box": [0, 0, 100, 100], "confidence": .9, "class_id": 2, "label": "car"},
        {"box": [0, 0, 100, 100], "confidence": .8, "class_id": 0, "label": "person"},
    ]
    assert len(non_max_suppression(detections)) == 2
