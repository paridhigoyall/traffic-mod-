"""Database session and ORM manager for the traffic pipeline."""

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import List, Optional, Tuple, Dict, Any
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from .models import Base, VehicleDetection, LicensePlateRecord, TrafficDensityRecord


class DatabaseManager:
    """Provides high-level database operations using SQLAlchemy ORM."""

    def __init__(self, db_url: str = "sqlite:///traffic_pipeline.db", echo: bool = False):
        self.engine = create_engine(db_url, echo=echo, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionFactory = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def get_session(self) -> Session:
        """Context manager for thread-safe ORM sessions."""
        session = self.SessionFactory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def log_frame_results(
        self,
        frame_index: int,
        detections: List[Dict[str, Any]],
        density_data: Dict[str, Any]
    ) -> Tuple[List[int], Optional[int]]:
        """Log vehicle detections, detected license plates, and density metrics for a frame.

        Args:
            frame_index: Sequence frame number.
            detections: List of dicts containing vehicle detections and associated plates.
            density_data: Aggregated counts and LSTM density prediction.

        Returns:
            Tuple of (list of created vehicle record IDs, created density record ID)
        """
        now = datetime.now(timezone.utc)
        vehicle_ids = []
        density_id = None

        with self.get_session() as session:
            # 1. Insert vehicle detections and attached license plates
            for det in detections:
                bbox = det["bbox"]
                v_record = VehicleDetection(
                    frame_index=frame_index,
                    timestamp=now,
                    track_id=det.get("track_id"),
                    vehicle_type=det.get("class_name", "vehicle"),
                    confidence=float(det.get("confidence", 0.0)),
                    bbox_x1=float(bbox[0]),
                    bbox_y1=float(bbox[1]),
                    bbox_x2=float(bbox[2]),
                    bbox_y2=float(bbox[3]),
                    speed_estimate_kmh=det.get("speed_kmh")
                )
                session.add(v_record)
                session.flush()  # Generates v_record.id
                vehicle_ids.append(v_record.id)

                plate_info = det.get("plate")
                if plate_info and plate_info.get("text"):
                    plate_record = LicensePlateRecord(
                        vehicle_id=v_record.id,
                        plate_text=plate_info["text"],
                        confidence=float(plate_info.get("confidence", 0.0)),
                        crop_path=plate_info.get("crop_path"),
                        created_at=now,
                        validation_status=plate_info.get("status", "VALID")
                    )
                    session.add(plate_record)

            # 2. Insert traffic density record
            if density_data:
                breakdown = density_data.get("breakdown", {})
                d_record = TrafficDensityRecord(
                    frame_index=frame_index,
                    timestamp=now,
                    total_vehicles=density_data.get("total_vehicles", 0),
                    car_count=breakdown.get("car", 0),
                    bus_count=breakdown.get("bus", 0),
                    truck_count=breakdown.get("truck", 0),
                    motorcycle_count=breakdown.get("motorcycle", 0),
                    occupancy_ratio=float(density_data.get("occupancy_ratio", 0.0)),
                    predicted_density=float(density_data.get("predicted_density", 0.0)),
                    congestion_level=density_data.get("congestion_level", "LOW")
                )
                session.add(d_record)
                session.flush()
                density_id = d_record.id

        return vehicle_ids, density_id

    def get_recent_density_history(self, limit: int = 50) -> List[TrafficDensityRecord]:
        """Fetch recent density records for time-series trend analysis."""
        with self.get_session() as session:
            records = (
                session.query(TrafficDensityRecord)
                .order_by(TrafficDensityRecord.frame_index.desc())
                .limit(limit)
                .all()
            )
            return list(reversed(records))
