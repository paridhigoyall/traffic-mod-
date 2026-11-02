"""Comprehensive image preprocessing pipeline for vehicle detection and ANPR."""

from typing import List, Tuple, Optional
import cv2
import numpy as np

from ..config import PreprocessingConfig


class ImageProcessor:
    """Encapsulates image filtering, edge detection, CLAHE, and morphological ops."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_tile_grid_size
        )

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert BGR image to grayscale."""
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def denoise_bilateral(self, gray: np.ndarray) -> np.ndarray:
        """Edge-preserving bilateral filtering to reduce sensor noise."""
        return cv2.bilateralFilter(
            gray,
            d=self.config.bilateral_d,
            sigmaColor=self.config.bilateral_sigma_color,
            sigmaSpace=self.config.bilateral_sigma_space
        )

    def enhance_contrast_clahe(self, gray: np.ndarray) -> np.ndarray:
        """Contrast Limited Adaptive Histogram Equalization for illumination robustness."""
        return self.clahe.apply(gray)

    def adaptive_threshold(self, gray: np.ndarray) -> np.ndarray:
        """Adaptive Gaussian thresholding for binarization under non-uniform lighting."""
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

    def canny_edges(self, gray: np.ndarray) -> np.ndarray:
        """Canny edge detection."""
        return cv2.Canny(
            gray,
            threshold1=self.config.canny_thresh1,
            threshold2=self.config.canny_thresh2
        )

    def morphological_close(
        self,
        binary: np.ndarray,
        kernel_size: Tuple[int, int] = (17, 3)
    ) -> np.ndarray:
        """Morphological closing using a rectangular kernel to join character blobs."""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    def preprocess_for_ocr(self, plate_crop: np.ndarray) -> np.ndarray:
        """Optimized preprocessing sequence for license plate character recognition.

        Pipeline:
        Grayscale -> CLAHE -> Bilateral Filter -> Otsu Thresholding -> Dilation
        """
        gray = self.to_grayscale(plate_crop)
        enhanced = self.enhance_contrast_clahe(gray)
        smoothed = self.denoise_bilateral(enhanced)

        # Otsu thresholding with slight blur
        _, binary = cv2.threshold(
            smoothed,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return binary

    def extract_plate_candidate_regions(
        self,
        vehicle_crop: np.ndarray,
        min_aspect: float = 1.8,
        max_aspect: float = 6.0,
        min_area: int = 400
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """Isolate potential license plate contours from a vehicle bounding box.

        Args:
            vehicle_crop: BGR image slice containing the detected vehicle.
            min_aspect: Minimum width/height aspect ratio for license plates.
            max_aspect: Maximum width/height aspect ratio for license plates.
            min_area: Minimum pixel area.

        Returns:
            List of (cropped_plate_bgr, (x, y, w, h) in vehicle_crop coordinate space).
        """
        if vehicle_crop is None or vehicle_crop.size == 0:
            return []

        vh, vw = vehicle_crop.shape[:2]
        # Restrict candidate search primarily to lower 65% of vehicle
        roi_y_start = int(vh * 0.35)
        roi = vehicle_crop[roi_y_start:vh, 0:vw]
        if roi.size == 0:
            return []

        gray = self.to_grayscale(roi)
        enhanced = self.enhance_contrast_clahe(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

        # Vertical edge enhancement using Sobel filter
        grad_x = cv2.Sobel(blurred, cv2.CV_16S, 1, 0, ksize=3)
        abs_grad_x = cv2.convertScaleAbs(grad_x)

        # Thresholding
        _, thresh = cv2.threshold(
            abs_grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Connect horizontal characters into single plate block
        closed = self.morphological_close(thresh, kernel_size=(17, 3))

        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect_ratio = float(w) / max(1, h)

            if min_aspect <= aspect_ratio <= max_aspect and area >= min_area:
                # Map y back to full vehicle_crop
                full_y = y + roi_y_start
                # Ensure bounded within vehicle_crop
                pad_x = int(w * 0.05)
                pad_y = int(h * 0.05)
                x1 = max(0, x - pad_x)
                y1 = max(0, full_y - pad_y)
                x2 = min(vw, x + w + pad_x)
                y2 = min(vh, full_y + h + pad_y)

                candidate_img = vehicle_crop[y1:y2, x1:x2]
                if candidate_img.size > 0:
                    candidates.append((candidate_img, (x1, y1, x2 - x1, y2 - y1)))

        # Also fallback: provide bottom-center strip if no contours matched
        if not candidates and vh > 60 and vw > 60:
            def_w = int(vw * 0.5)
            def_h = int(vh * 0.25)
            def_x = int((vw - def_w) / 2)
            def_y = int(vh * 0.65)
            fallback_img = vehicle_crop[def_y:def_y + def_h, def_x:def_x + def_w]
            if fallback_img.size > 0:
                candidates.append((fallback_img, (def_x, def_y, def_w, def_h)))

        return candidates

