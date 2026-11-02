"""Unit and integration tests for the traffic management pipeline."""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unittest
import numpy as np
import torch

from traffic_pipeline.config import PipelineConfig, LSTMConfig
from traffic_pipeline.preprocessing.image_processor import ImageProcessor
from traffic_pipeline.detection.yolo_detector import YOLODetector
from traffic_pipeline.anpr.plate_detector import ANPRSystem
from traffic_pipeline.density.lstm_model import TrafficDensityLSTM, DensityCalculator
from traffic_pipeline.database.db_manager import DatabaseManager
from traffic_pipeline.database.models import VehicleDetection, LicensePlateRecord, TrafficDensityRecord
from traffic_pipeline.pipeline import TrafficPipeline


class TestTrafficPipeline(unittest.TestCase):
    """Test suite for individual and integrated components."""

    def setUp(self):
        # Create synthetic test frame (640x480x3)
        self.test_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        # Draw some mock objects (rectangles resembling vehicles)
        cv2 = __import__("cv2")
        cv2.rectangle(self.test_frame, (100, 150), (250, 300), (40, 40, 40), -1)
        cv2.rectangle(self.test_frame, (130, 260), (220, 290), (240, 240, 240), -1)

    def test_image_processor(self):
        """Verify image preprocessing filters and morphology."""
        processor = ImageProcessor()
        gray = processor.to_grayscale(self.test_frame)
        self.assertEqual(len(gray.shape), 2)

        denoised = processor.denoise_bilateral(gray)
        self.assertEqual(denoised.shape, gray.shape)

        enhanced = processor.enhance_contrast_clahe(gray)
        self.assertEqual(enhanced.shape, gray.shape)

        thresh = processor.adaptive_threshold(gray)
        self.assertEqual(thresh.shape, gray.shape)

        candidates = processor.extract_plate_candidate_regions(self.test_frame[150:300, 100:250])
        self.assertIsInstance(candidates, list)

    def test_database_orm(self):
        """Verify SQLAlchemy ORM session, insertion, and relations."""
        test_db = "sqlite:///:memory:"
        db = DatabaseManager(db_url=test_db)

        mock_detections = [
            {
                "bbox": [100, 150, 250, 300],
                "confidence": 0.92,
                "class_name": "car",
                "track_id": 1,
                "plate": {
                    "text": "KA01AB1234",
                    "confidence": 0.89,
                    "status": "VALID",
                    "crop_path": None
                }
            }
        ]
        mock_density = {
            "total_vehicles": 1,
            "breakdown": {"car": 1, "bus": 0, "truck": 0, "motorcycle": 0},
            "occupancy_ratio": 0.12,
            "predicted_density": 0.35,
            "congestion_level": "MODERATE"
        }

        v_ids, d_id = db.log_frame_results(1, mock_detections, mock_density)
        self.assertEqual(len(v_ids), 1)
        self.assertIsNotNone(d_id)

        history = db.get_recent_density_history(10)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].congestion_level, "MODERATE")

    def test_lstm_density(self):
        """Verify LSTM model forward pass and output bounds."""
        lstm = TrafficDensityLSTM(input_dim=6, hidden_dim=32, num_layers=2, output_dim=1)
        dummy_input = torch.randn(2, 10, 6)  # (batch=2, seq_len=10, features=6)
        output = lstm(dummy_input)
        self.assertEqual(output.shape, (2, 1))
        # Ensure sigmoid bounds [0, 1]
        self.assertTrue(torch.all(output >= 0.0) and torch.all(output <= 1.0))

    def test_density_calculator(self):
        """Verify rolling buffer and prediction pipeline."""
        calc = DensityCalculator(LSTMConfig(sequence_length=5))
        mock_dets = [{"class_name": "car", "bbox": [10, 10, 100, 100]}]
        result = calc.update_and_predict(mock_dets, (480, 640))

        self.assertIn("predicted_density", result)
        self.assertIn("congestion_level", result)
        self.assertIn(result["congestion_level"], ["LOW", "MODERATE", "HIGH", "SEVERE"])

    def test_end_to_end_frame(self):
        """Test full pipeline on a single frame."""
        config = PipelineConfig()
        config.db.db_url = "sqlite:///:memory:"
        pipeline = TrafficPipeline(config)

        annotated_frame, telemetry = pipeline.process_frame(
            self.test_frame,
            frame_index=1,
            run_anpr=False,
            save_plate_crops=False
        )

        self.assertEqual(annotated_frame.shape, self.test_frame.shape)
        self.assertIn("density", telemetry)
        self.assertIn("detections", telemetry)


if __name__ == "__main__":
    unittest.main()
