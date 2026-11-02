"""Configuration module for Traffic Management and Vehicle Detection Pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class PreprocessingConfig:
    """Image processing configuration parameters."""
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    clahe_clip_limit: float = 3.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    canny_thresh1: int = 50
    canny_thresh2: int = 150
    morph_kernel_size: Tuple[int, int] = (5, 5)


@dataclass
class ANPRConfig:
    """Automatic Number Plate Recognition (ANPR) configuration."""
    min_plate_aspect_ratio: float = 1.8
    max_plate_aspect_ratio: float = 6.0
    min_plate_area: int = 800
    max_plate_area: int = 40000
    ocr_languages: List[str] = field(default_factory=lambda: ["en"])
    ocr_min_confidence: float = 0.35
    regex_pattern: str = r"[A-Z0-9]{4,10}"


@dataclass
class YOLOConfig:
    """YOLO vehicle detection and tracking configuration."""
    model_name: str = "yolov8n.pt"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    # COCO class IDs: 2: car, 3: motorcycle, 5: bus, 7: truck
    target_classes: List[int] = field(default_factory=lambda: [2, 3, 5, 7])
    class_names: dict = field(default_factory=lambda: {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    })
    enable_tracking: bool = True
    tracker_type: str = "bytetrack.yaml"


@dataclass
class LSTMConfig:
    """LSTM traffic density forecasting configuration."""
    sequence_length: int = 10
    input_dim: int = 6  # [total_vehicles, cars, buses, trucks, motorcycles, occupancy_ratio]
    hidden_dim: int = 64
    num_layers: int = 2
    output_dim: int = 1  # Predicted future vehicle density index [0.0 - 1.0]
    dropout: float = 0.2
    model_weights_path: Path = Path("traffic_pipeline/weights/density_lstm.pth")


@dataclass
class DatabaseConfig:
    """SQLAlchemy ORM Database configuration."""
    db_url: str = "sqlite:///traffic_pipeline.db"
    echo_queries: bool = False


@dataclass
class PipelineConfig:
    """Master pipeline configuration combining all modules."""
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    anpr: ANPRConfig = field(default_factory=ANPRConfig)
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    db: DatabaseConfig = field(default_factory=DatabaseConfig)
    output_dir: Path = Path("pipeline_output")

