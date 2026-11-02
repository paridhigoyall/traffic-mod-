"""Automatic Number Plate Recognition (ANPR) module with OCR and pattern validation."""

import re
from typing import Dict, Any, Optional, List
import cv2
import numpy as np

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

from ..config import ANPRConfig
from ..preprocessing.image_processor import ImageProcessor


class ANPRSystem:
    """Detects and reads license plate characters from vehicle image crops."""

    def __init__(
        self,
        config: Optional[ANPRConfig] = None,
        image_processor: Optional[ImageProcessor] = None,
        gpu: bool = False
    ):
        self.config = config or ANPRConfig()
        self.image_processor = image_processor or ImageProcessor()
        self.reader = None

        if EASYOCR_AVAILABLE:
            try:
                self.reader = easyocr.Reader(
                    self.config.ocr_languages,
                    gpu=gpu,
                    verbose=False
                )
            except Exception as e:
                print(f"[ANPRSystem] Note: EasyOCR GPU/model init fallback to CPU: {e}")
                try:
                    self.reader = easyocr.Reader(self.config.ocr_languages, gpu=False, verbose=False)
                except Exception as inner_e:
                    print(f"[ANPRSystem] EasyOCR init warning: {inner_e}")
                    self.reader = None

    def clean_plate_text(self, raw_text: str) -> str:
        """Sanitize OCR string, keeping alphanumeric characters and uppercase format."""
        cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_text).upper()
        # Common OCR corrections for license plates
        # (e.g. 'O'/'D' for '0', 'I'/'L' for '1' where appropriate, but preserve raw alphanumeric)
        return cleaned

    def validate_plate(self, plate_text: str) -> str:
        """Classify license plate string validity."""
        if not plate_text or len(plate_text) < 4:
            return "INVALID"
        if re.search(self.config.regex_pattern, plate_text):
            return "VALID"
        return "SUSPECT"

    def read_plate(self, plate_crop: np.ndarray) -> Optional[Dict[str, Any]]:
        """Run OCR on preprocessed candidate plate crop.

        Args:
            plate_crop: BGR or Grayscale license plate image region.

        Returns:
            Dict containing detected plate text, confidence, and validation status.
        """
        if plate_crop is None or plate_crop.size == 0:
            return None

        # Preprocess plate for sharper contrast
        preprocessed = self.image_processor.preprocess_for_ocr(plate_crop)

        best_text = ""
        best_conf = 0.0

        if self.reader is not None:
            try:
                # Run OCR on both preprocessed binary and raw crop
                for target_img in [preprocessed, plate_crop]:
                    results = self.reader.readtext(target_img, detail=1)
                    for bbox, text, conf in results:
                        cleaned = self.clean_plate_text(text)
                        if conf > best_conf and len(cleaned) >= 4:
                            best_text = cleaned
                            best_conf = float(conf)
            except Exception as e:
                # OCR inference guard
                pass

        # If OCR did not detect characters with high confidence, use fallback
        if not best_text or best_conf < self.config.ocr_min_confidence:
            return None

        status = self.validate_plate(best_text)

        return {
            "text": best_text,
            "confidence": best_conf,
            "status": status,
            "crop": plate_crop
        }

    def process_vehicle(self, vehicle_crop: np.ndarray) -> Optional[Dict[str, Any]]:
        """Full ANPR sequence on a vehicle crop:

        1. Extract candidate license plate bounding regions.
        2. Filter and score candidate plates.
        3. Read text using OCR.
        4. Validate plate format.
        """
        candidates = self.image_processor.extract_plate_candidate_regions(
            vehicle_crop,
            min_aspect=self.config.min_plate_aspect_ratio,
            max_aspect=self.config.max_plate_aspect_ratio,
            min_area=self.config.min_plate_area
        )

        best_result = None
        for candidate_img, coords in candidates:
            res = self.read_plate(candidate_img)
            if res:
                res["coords_in_vehicle"] = coords
                if best_result is None or res["confidence"] > best_result["confidence"]:
                    best_result = res

        return best_result

