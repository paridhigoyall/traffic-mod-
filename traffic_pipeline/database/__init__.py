"""Database module initialization."""

from .models import Base, VehicleDetection, LicensePlateRecord, TrafficDensityRecord
from .db_manager import DatabaseManager

__all__ = [
    "Base",
    "VehicleDetection",
    "LicensePlateRecord",
    "TrafficDensityRecord",
    "DatabaseManager"
]

