"""Master Traffic Management Pipeline combining Image Preprocessing, YOLO, ANPR, ORM, and LSTM."""

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import cv2
import numpy as np

from .config import PipelineConfig
from .preprocessing.image_processor import ImageProcessor
from .detection.yolo_detector import YOLODetector
from .anpr.plate_detector import ANPRSystem
from .density.lstm_model import DensityCalculator
from .database.db_manager import DatabaseManager


class TrafficPipeline:
    """End-to-end traffic analytics pipeline."""

    # Colors for visualization (BGR)
    COLORS = {
        "car": (0, 255, 128),         # Bright green
        "bus": (255, 140, 0),         # Orange
        "truck": (0, 165, 255),       # Deep orange
        "motorcycle": (255, 0, 255),  # Magenta
        "plate": (0, 255, 255),       # Yellow
        "hud_bg": (20, 20, 20),
        "text": (255, 255, 255)
    }

    CONGESTION_COLORS = {
        "LOW": (0, 220, 0),
        "MODERATE": (0, 215, 255),
        "HIGH": (0, 140, 255),
        "SEVERE": (0, 0, 255)
    }

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

        # Initialize sub-components
        self.image_processor = ImageProcessor(self.config.preprocessing)
        self.yolo_detector = YOLODetector(self.config.yolo)
        self.anpr_system = ANPRSystem(self.config.anpr, image_processor=self.image_processor)
        self.density_calculator = DensityCalculator(self.config.lstm)
        self.db_manager = DatabaseManager(self.config.db.db_url, echo=self.config.db.echo_queries)

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.plate_crops_dir = self.config.output_dir / "plate_crops"
        self.plate_crops_dir.mkdir(parents=True, exist_ok=True)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        run_anpr: bool = True,
        save_plate_crops: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Execute full end-to-end pipeline on a single frame.

        Args:
            frame: Input BGR numpy image frame.
            frame_index: Sequential frame identifier.
            run_anpr: Whether to trigger ANPR OCR on detected vehicle crops.
            save_plate_crops: Whether to persist license plate image crops to disk.

        Returns:
            Tuple of (annotated_frame, telemetry_dict)
        """
        if frame is None or frame.size == 0:
            raise ValueError("Invalid frame passed to TrafficPipeline")

        h, w = frame.shape[:2]

        # Stage 1: YOLO Vehicle Detection & Multi-Object Tracking
        raw_detections = self.yolo_detector.detect(frame, persist=True)

        # Stage 2: ANPR License Plate Recognition per vehicle
        enriched_detections = []
        for det in raw_detections:
            v_crop = det["crop"]
            plate_info = None

            if run_anpr and v_crop is not None and v_crop.size > 0:
                plate_result = self.anpr_system.process_vehicle(v_crop)
                if plate_result and plate_result.get("text"):
                    plate_crop = plate_result.get("crop")
                    crop_filename = None
                    if save_plate_crops and plate_crop is not None:
                        crop_filename = str(
                            self.plate_crops_dir / f"frame_{frame_index}_tr_{det.get('track_id', 0)}_{plate_result['text']}.jpg"
                        )
                        try:
                            cv2.imwrite(crop_filename, plate_crop)
                        except Exception:
                            crop_filename = None

                    plate_info = {
                        "text": plate_result["text"],
                        "confidence": plate_result["confidence"],
                        "status": plate_result["status"],
                        "crop_path": crop_filename
                    }

            det["plate"] = plate_info
            enriched_detections.append(det)

        # Stage 3: Temporal Traffic Density Calculation & LSTM Prediction
        density_data = self.density_calculator.update_and_predict(enriched_detections, (h, w))

        # Stage 4: ORM Database Persistence
        vehicle_ids, density_id = self.db_manager.log_frame_results(
            frame_index=frame_index,
            detections=enriched_detections,
            density_data=density_data
        )

        # Stage 5: Annotate Frame with HUD & Detections
        annotated_frame = self._render_visualizations(
            frame.copy(),
            enriched_detections,
            density_data,
            frame_index
        )

        telemetry = {
            "frame_index": frame_index,
            "vehicle_count": len(enriched_detections),
            "density": density_data,
            "detections": enriched_detections,
            "logged_db_vehicle_ids": vehicle_ids,
            "logged_db_density_id": density_id
        }

        return annotated_frame, telemetry

    def _render_visualizations(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        density_data: Dict[str, Any],
        frame_index: int
    ) -> np.ndarray:
        """Render detection boxes, plate tags, and a traffic density telemetry HUD."""
        h, w = frame.shape[:2]

        # 1. Draw vehicle bounding boxes and plates
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_name = det.get("class_name", "vehicle")
            color = self.COLORS.get(cls_name, (0, 255, 0))
            track_id = det.get("track_id")

            # Draw vehicle bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{cls_name.upper()}"
            if track_id is not None:
                label += f" #{track_id}"
            label += f" {det['confidence']:.2f}"

            # Label banner
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - 20)), (x1 + tw + 6, max(0, y1)), color, -1)
            cv2.putText(
                frame, label, (x1 + 3, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
            )

            # Draw plate tag if detected
            plate = det.get("plate")
            if plate and plate.get("text"):
                plate_txt = f"[{plate['text']}] {plate['confidence']:.2f}"
                p_color = self.COLORS["plate"]
                cv2.putText(
                    frame, plate_txt, (x1, min(h - 5, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, p_color, 2, cv2.LINE_AA
                )

        # 2. Render Telemetry HUD Banner (Top Left)
        hud_w, hud_h = 360, 140
        hud_roi = frame[10:10 + hud_h, 10:10 + hud_w]
        overlay = hud_roi.copy()
        cv2.rectangle(overlay, (0, 0), (hud_w, hud_h), self.COLORS["hud_bg"], -1)
        cv2.addWeighted(overlay, 0.75, hud_roi, 0.25, 0, hud_roi)

        # Border
        cv2.rectangle(frame, (10, 10), (10 + hud_w, 10 + hud_h), (80, 80, 80), 1)

        # Header
        cv2.putText(
            frame, f"TRAFFIC AI PIPELINE (Frame #{frame_index:04d})",
            (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
        )

        # Vehicle counts
        counts = density_data.get("breakdown", {})
        count_txt = f"Vehicles: {density_data['total_vehicles']} (C:{counts.get('car', 0)} B:{counts.get('bus', 0)} T:{counts.get('truck', 0)} M:{counts.get('motorcycle', 0)})"
        cv2.putText(frame, count_txt, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        # Occupancy
        occ_txt = f"Occupancy Ratio: {density_data['occupancy_ratio'] * 100:.1f}%"
        cv2.putText(frame, occ_txt, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        # LSTM Density Index & Congestion level
        pred_dens = density_data["predicted_density"]
        level = density_data["congestion_level"]
        cong_color = self.CONGESTION_COLORS.get(level, (0, 255, 0))

        cv2.putText(
            frame, f"LSTM Density Index: {pred_dens:.3f}",
            (20, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"State: {level}",
            (20, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.55, cong_color, 2, cv2.LINE_AA
        )

        # Draw mini density bar gauge
        bar_x1, bar_y1, bar_x2, bar_y2 = 180, 115, 350, 127
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (50, 50, 50), -1)
        fill_w = int((bar_x2 - bar_x1) * np.clip(pred_dens, 0.0, 1.0))
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), cong_color, -1)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (200, 200, 200), 1)

        return frame

