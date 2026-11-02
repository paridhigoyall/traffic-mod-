"""SQLAlchemy ORM database models for traffic monitoring pipeline."""

from datetime import datetime, timezone
from typing import Optional, List
from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    DateTime,
    ForeignKey,
    Index
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def get_utc_now():
    return datetime.now(timezone.utc)


class VehicleDetection(Base):
    """ORM model storing individual vehicle detections and tracking state."""
    __tablename__ = "vehicle_detections"

    id = Column(Integer, primary_key=True, autoincrement=True)
    frame_index = Column(Integer, nullable=False, index=True)
    timestamp = Column(DateTime, default=get_utc_now, nullable=False, index=True)
    track_id = Column(Integer, nullable=True, index=True)
    vehicle_type = Column(String(32), nullable=False)
    confidence = Column(Float, nullable=False)
    bbox_x1 = Column(Float, nullable=False)
    bbox_y1 = Column(Float, nullable=False)
    bbox_x2 = Column(Float, nullable=False)
    bbox_y2 = Column(Float, nullable=False)
    speed_estimate_kmh = Column(Float, nullable=True)

    # Relationship to ANPR plates
    license_plates = relationship(
        "LicensePlateRecord",
        back_populates="vehicle",
        cascade="all, delete-orphan"
    )

    def to_dict(self):
        return {
            "id": self.id,
            "frame_index": self.frame_index,
            "timestamp": self.timestamp.isoformat(),
            "track_id": self.track_id,
            "vehicle_type": self.vehicle_type,
            "confidence": round(self.confidence, 4),
            "bbox": [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2],
            "speed_estimate_kmh": self.speed_estimate_kmh,
        }


class LicensePlateRecord(Base):
    """ORM model storing extracted license plates from ANPR."""
    __tablename__ = "license_plate_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    vehicle_id = Column(Integer, ForeignKey("vehicle_detections.id"), nullable=True, index=True)
    plate_text = Column(String(32), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    crop_path = Column(String(256), nullable=True)
    created_at = Column(DateTime, default=get_utc_now, nullable=False)
    validation_status = Column(String(32), default="VALID")  # VALID, SUSPECT, UNVERIFIED

    vehicle = relationship("VehicleDetection", back_populates="license_plates")

    def to_dict(self):
        return {
            "id": self.id,
            "vehicle_id": self.vehicle_id,
            "plate_text": self.plate_text,
            "confidence": round(self.confidence, 4),
            "crop_path": self.crop_path,
            "created_at": self.created_at.isoformat(),
            "validation_status": self.validation_status
        }


class TrafficDensityRecord(Base):
    """ORM model storing aggregated traffic flow and LSTM density predictions."""
    __tablename__ = "traffic_density_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    frame_index = Column(Integer, nullable=False, index=True)
    timestamp = Column(DateTime, default=get_utc_now, nullable=False, index=True)
    total_vehicles = Column(Integer, nullable=False)
    car_count = Column(Integer, default=0)
    bus_count = Column(Integer, default=0)
    truck_count = Column(Integer, default=0)
    motorcycle_count = Column(Integer, default=0)
    occupancy_ratio = Column(Float, default=0.0)
    predicted_density = Column(Float, nullable=False)  # Density output from LSTM [0.0 - 1.0]
    congestion_level = Column(String(32), nullable=False)  # LOW, MODERATE, HIGH, SEVERE

    def to_dict(self):
        return {
            "id": self.id,
            "frame_index": self.frame_index,
            "timestamp": self.timestamp.isoformat(),
            "total_vehicles": self.total_vehicles,
            "breakdown": {
                "cars": self.car_count,
                "buses": self.bus_count,
                "trucks": self.truck_count,
                "motorcycles": self.motorcycle_count,
            },
            "occupancy_ratio": round(self.occupancy_ratio, 4),
            "predicted_density": round(self.predicted_density, 4),
            "congestion_level": self.congestion_level
        }
