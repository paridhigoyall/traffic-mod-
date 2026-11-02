"""PyTorch LSTM neural network for temporal traffic density calculation and forecasting."""

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn

from ..config import LSTMConfig


class TrafficDensityLSTM(nn.Module):
    """Multi-layer LSTM model for traffic density and congestion state forecasting."""

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (batch_size, seq_len, input_dim)

        Returns:
            Tensor of shape (batch_size, output_dim) with values in [0.0, 1.0].
        """
        # LSTM forward
        out, (hn, cn) = self.lstm(x)
        # Use last time step output
        last_step = out[:, -1, :]
        feat = self.dropout(self.relu(self.fc1(last_step)))
        pred = self.sigmoid(self.fc2(feat))
        return pred


class DensityCalculator:
    """Manages rolling feature buffers, inference, and congestion classification."""

    # Passenger Car Equivalent (PCE) weights
    PCE_WEIGHTS = {
        "car": 1.0,
        "motorcycle": 0.5,
        "bus": 2.5,
        "truck": 3.0,
        "vehicle": 1.0
    }

    CONGESTION_LEVELS = [
        (0.25, "LOW"),
        (0.55, "MODERATE"),
        (0.80, "HIGH"),
        (1.01, "SEVERE")
    ]

    def __init__(self, config: Optional[LSTMConfig] = None, device: Optional[str] = None):
        self.config = config or LSTMConfig()
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = TrafficDensityLSTM(
            input_dim=self.config.input_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            output_dim=self.config.output_dim,
            dropout=self.config.dropout
        ).to(self.device)

        self.history_buffer: List[List[float]] = []

        # Load weights or warm-start if path exists
        if self.config.model_weights_path.exists():
            try:
                state_dict = torch.load(self.config.model_weights_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
            except Exception as e:
                print(f"[DensityCalculator] Warning loading weights: {e}, initializing baseline.")
                self._train_baseline_weights()
        else:
            self._train_baseline_weights()

        self.model.eval()

    def compute_frame_features(
        self,
        detections: List[Dict[str, Any]],
        frame_shape: Tuple[int, int]
    ) -> Tuple[List[float], Dict[str, int], float]:
        """Compute instantaneous feature vector from detections in a single frame.

        Vector components:
        [total_vehicles, car_count, bus_count, truck_count, motorcycle_count, occupancy_ratio]
        """
        fh, fw = frame_shape[:2]
        frame_area = float(fh * fw) if fh > 0 and fw > 0 else 1.0

        counts = {"car": 0, "bus": 0, "truck": 0, "motorcycle": 0}
        occupied_pixels = 0.0

        for det in detections:
            cls_name = det.get("class_name", "car")
            counts[cls_name] = counts.get(cls_name, 0) + 1

            bbox = det["bbox"]
            bw = max(0, bbox[2] - bbox[0])
            bh = max(0, bbox[3] - bbox[1])
            occupied_pixels += (bw * bh)

        total_vehicles = len(detections)
        occupancy_ratio = min(1.0, occupied_pixels / frame_area)

        # Normalized feature vector for LSTM input
        feature_vector = [
            float(total_vehicles) / 30.0,
            float(counts["car"]) / 25.0,
            float(counts["bus"]) / 10.0,
            float(counts["truck"]) / 10.0,
            float(counts["motorcycle"]) / 25.0,
            float(occupancy_ratio)
        ]

        return feature_vector, counts, occupancy_ratio

    def classify_congestion(self, density_score: float) -> str:
        """Map continuous density score [0.0 - 1.0] to category."""
        for threshold, label in self.CONGESTION_LEVELS:
            if density_score <= threshold:
                return label
        return "SEVERE"

    def update_and_predict(
        self,
        detections: List[Dict[str, Any]],
        frame_shape: Tuple[int, int]
    ) -> Dict[str, Any]:
        """Add current frame features to sequence buffer and predict density."""
        feat_vec, counts, occ_ratio = self.compute_frame_features(detections, frame_shape)
        self.history_buffer.append(feat_vec)

        # Maintain buffer up to sequence_length
        seq_len = self.config.sequence_length
        if len(self.history_buffer) > seq_len:
            self.history_buffer.pop(0)

        # Pad with initial frame if buffer is not full yet
        if len(self.history_buffer) < seq_len:
            pad_needed = seq_len - len(self.history_buffer)
            seq_data = [self.history_buffer[0]] * pad_needed + self.history_buffer
        else:
            seq_data = self.history_buffer

        # Tensor conversion
        inp_tensor = torch.tensor([seq_data], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            pred_density = self.model(inp_tensor).item()

        congestion_level = self.classify_congestion(pred_density)

        return {
            "total_vehicles": len(detections),
            "breakdown": counts,
            "occupancy_ratio": occ_ratio,
            "predicted_density": pred_density,
            "congestion_level": congestion_level
        }

    def _train_baseline_weights(self):
        """Train baseline weights using simulated traffic dynamics (Greenshields model)."""
        self.config.model_weights_path.parent.mkdir(parents=True, exist_ok=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
        criterion = nn.MSELoss()

        # Generate synthetic sequences of traffic volume and density
        np.random.seed(42)
        torch.manual_seed(42)

        X_train = []
        Y_train = []

        for _ in range(250):
            base_vol = np.random.uniform(0.1, 0.9)
            seq = []
            for t in range(self.config.sequence_length):
                noise = np.random.normal(0, 0.05)
                vol = np.clip(base_vol + noise, 0.0, 1.0)
                cars = vol * 0.7
                buses = vol * 0.1
                trucks = vol * 0.1
                motos = vol * 0.1
                occ = np.clip(vol * 0.85 + np.random.normal(0, 0.02), 0.0, 1.0)
                seq.append([vol, cars, buses, trucks, motos, occ])

            # Future density target is weighted volume + occupancy
            future_density = np.clip(0.6 * base_vol + 0.4 * occ, 0.0, 1.0)
            X_train.append(seq)
            Y_train.append([future_density])

        X_t = torch.tensor(X_train, dtype=torch.float32, device=self.device)
        Y_t = torch.tensor(Y_train, dtype=torch.float32, device=self.device)

        self.model.train()
        for epoch in range(40):
            optimizer.zero_grad()
            out = self.model(X_t)
            loss = criterion(out, Y_t)
            loss.backward()
            optimizer.step()

        self.model.eval()
        try:
            torch.save(self.model.state_dict(), self.config.model_weights_path)
        except Exception:
            pass

