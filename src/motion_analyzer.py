import cv2
import numpy as np

class MotionAnalyzer:
    """Score each tile by the fraction of pixels with significant frame change."""
    def __init__(self, pixel_threshold=25, blur_kernel=5):
        if pixel_threshold < 0:
            raise ValueError("pixel_threshold must be >= 0")
        if blur_kernel < 1 or blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd number")
        self.pixel_threshold, self.blur_kernel = pixel_threshold, blur_kernel

    def to_gray(self, frame):
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError("Invalid input frame")
        gray = frame if len(frame.shape) == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.blur_kernel > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_kernel,self.blur_kernel), 0)
        return gray

    def calculate_scores(self, previous_frame, current_frame, tiles):
        if previous_frame is None or current_frame is None:
            raise ValueError("Both previous and current frames are required")
        prev, curr = self.to_gray(previous_frame), self.to_gray(current_frame)
        if prev.shape != curr.shape:
            raise ValueError("Previous and current frames must have same dimensions")
        diff = cv2.absdiff(prev, curr)
        _, mask = cv2.threshold(diff, self.pixel_threshold, 255, cv2.THRESH_BINARY)
        height,width = mask.shape[:2]
        scores = {}
        for tile in tiles:
            x1=max(0,min(width,int(tile["x1"]))); x2=max(0,min(width,int(tile["x2"])))
            y1=max(0,min(height,int(tile["y1"]))); y2=max(0,min(height,int(tile["y2"])))
            region=mask[y1:y2,x1:x2]
            scores[int(tile["tile_id"])] = float(np.count_nonzero(region)/region.size) if region.size else 0.0
        return scores
