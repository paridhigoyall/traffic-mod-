"""Traffic Management and Analytics Pipeline Package."""

import os
# Prevent OpenMP duplicate initialization crash on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from .config import PipelineConfig
from .preprocessing.image_processor import ImageProcessor
from .detection.yolo_detector import YOLODetector
from .anpr.plate_detector import ANPRSystem
from .density.lstm_model import TrafficDensityLSTM, DensityCalculator
from .database.db_manager import DatabaseManager
from .pipeline import TrafficPipeline

__all__ = [
    "PipelineConfig",
    "ImageProcessor",
    "YOLODetector",
    "ANPRSystem",
    "TrafficDensityLSTM",
    "DensityCalculator",
    "DatabaseManager",
    "TrafficPipeline",
]
