"""CLI executable script to run the Traffic Analysis Pipeline."""

import os
# Prevent OpenMP duplicate initialization crash on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from pathlib import Path
import time
import cv2
from tqdm import tqdm

from traffic_pipeline.config import PipelineConfig
from traffic_pipeline.pipeline import TrafficPipeline


def run_pipeline_on_images(
    image_dir: Path,
    max_frames: int = 30,
    output_dir: Path = Path("pipeline_output"),
    enable_anpr: bool = True
):
    """Run pipeline across a directory of sequential traffic images."""
    config = PipelineConfig()
    config.output_dir = output_dir
    config.db.db_url = f"sqlite:///{output_dir / 'traffic_pipeline.db'}"

    print("=" * 60)
    print("INITIALIZING TRAFFIC AI PIPELINE")
    print(f"  • Image Directory: {image_dir}")
    print(f"  • YOLO Model:      {config.yolo.model_name}")
    print(f"  • Preprocessing:   Grayscale + Bilateral + CLAHE + Adaptive Thresh")
    print(f"  • ANPR:            {'Enabled (EasyOCR + Morphology)' if enable_anpr else 'Disabled'}")
    print(f"  • Density Predict: 2-Layer Temporal LSTM (SeqLen={config.lstm.sequence_length})")
    print(f"  • Database (ORM):  {config.db.db_url}")
    print("=" * 60)

    pipeline = TrafficPipeline(config)

    # Collect image files
    image_paths = sorted(
        list(image_dir.glob("*.jpg")) +
        list(image_dir.glob("*.png")) +
        list(image_dir.glob("*.jpeg"))
    )

    if not image_paths:
        print(f"[Error] No image files found in {image_dir}")
        return

    if max_frames > 0:
        image_paths = image_paths[:max_frames]

    print(f"Processing {len(image_paths)} frames...")
    annotated_dir = output_dir / "annotated_frames"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    telemetries = []

    for idx, img_path in enumerate(tqdm(image_paths, desc="Processing pipeline")):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        annotated_frame, telemetry = pipeline.process_frame(
            frame=frame,
            frame_index=idx + 1,
            run_anpr=enable_anpr,
            save_plate_crops=True
        )

        # Save annotated visualization
        out_path = annotated_dir / f"annotated_{img_path.name}"
        cv2.imwrite(str(out_path), annotated_frame)
        telemetries.append(telemetry)

    elapsed = time.time() - start_time
    fps = len(image_paths) / max(0.001, elapsed)

    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION SUMMARY")
    print(f"  • Total Frames Processed: {len(telemetries)}")
    print(f"  • Total Elapsed Time:     {elapsed:.2f}s ({fps:.2f} FPS)")
    print(f"  • Annotated Frames Saved: {annotated_dir}")

    # Query recent records from DB to verify ORM persistence
    recent_density = pipeline.db_manager.get_recent_density_history(limit=5)
    print(f"\n  • Sample Database Records Logged (SQLAlchemy ORM):")
    for r in recent_density:
        print(
            f"    - Frame #{r.frame_index:03d}: Total Vehicles={r.total_vehicles} "
            f"(Cars={r.car_count}, Buses={r.bus_count}, Trucks={r.truck_count}, Motos={r.motorcycle_count}) | "
            f"LSTM Density={r.predicted_density:.3f} | Congestion={r.congestion_level}"
        )
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="End-to-End Traffic Detection, ANPR, ORM & LSTM Pipeline")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"DETRAC\DETRAC-Images\DETRAC-Images\MVI_20051",
        help="Path to image directory sequence"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=15,
        help="Maximum frames to process"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="pipeline_output",
        help="Directory where results, database, and annotations are saved"
    )
    parser.add_argument(
        "--no-anpr",
        action="store_true",
        help="Disable ANPR OCR for faster vehicle-only detection"
    )

    args = parser.parse_args()
    run_pipeline_on_images(
        image_dir=Path(args.input_dir),
        max_frames=args.max_frames,
        output_dir=Path(args.output_dir),
        enable_anpr=not args.no_anpr
    )


if __name__ == "__main__":
    main()
