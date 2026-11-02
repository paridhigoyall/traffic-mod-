"""Vehicle detection and tracking module powered by YOLOv8."""

from typing import List, Dict, Any, Optional
import numpy as np
from ultralytics import YOLO

from ..config import YOLOConfig


class YOLODetector:
    """Performs multi-class vehicle detection and multi-object tracking (MOT)."""

    def __init__(self, config: Optional[YOLOConfig] = None):
        self.config = config or YOLOConfig()
        self.model = YOLO(self.config.model_name)
        self.target_classes = set(self.config.target_classes)

    def detect(self, frame: np.ndarray, persist: bool = True) -> List[Dict[str, Any]]:
        """Run YOLO inference with optional persistent multi-object tracking.

        Args:
            frame: BGR numpy image frame.
            persist: Keep track state between consecutive frames for video/image streams.

        Returns:
            List of detected vehicle dictionaries containing bbox, confidence,
            vehicle class, track_id, and cropped vehicle image.
        """
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]

        if self.config.enable_tracking:
            results = self.model.track(
                source=frame,
                persist=persist,
                tracker=self.config.tracker_type,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                classes=list(self.target_classes),
                verbose=False
            )
        else:
            results = self.model.predict(
                source=frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                classes=list(self.target_classes),
                verbose=False
            )

        detections = []
        if not results:
            return detections

        r = results[0]
        boxes = r.boxes

        if boxes is None or len(boxes) == 0:
            return detections

        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0].item())
            if cls_id not in self.target_classes:
                continue

            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(v) for v in xyxy]

            # Clip coordinates to frame boundary
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))

            track_id = None
            if box.id is not None:
                track_id = int(box.id[0].item())

            class_name = self.config.class_names.get(cls_id, "vehicle")
            vehicle_crop = frame[y1:y2, x1:x2].copy()

            detections.append({
                "index": i,
                "bbox": [x1, y1, x2, y2],
                "confidence": conf,
                "class_id": cls_id,
                "class_name": class_name,
                "track_id": track_id,
                "crop": vehicle_crop
            })

        return detections

