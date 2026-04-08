"""
Signal Processor
================
End-to-end signal processing pipeline.
Takes raw SensorReading objects and produces ML-ready feature vectors.
"""

import numpy as np
import logging
from typing import Dict, List, Optional
from src.acquisition.base_sensor import SensorReading
from src.processing.feature_extractor import FeatureExtractor

logger = logging.getLogger("nexus.processing")


class SignalProcessor:
    """Orchestrates feature extraction from multi-sensor data windows."""

    def __init__(self, config: dict):
        self.config = config
        self.window_size = config.get("window_size", 2.0)
        self.window_overlap = config.get("window_overlap", 1.0)
        self.extractor = FeatureExtractor(config)
        self._feature_history: List[np.ndarray] = []
        self._history_max = 100  # Keep last N feature vectors for normalization
        self._running_mean: Optional[np.ndarray] = None
        self._running_std: Optional[np.ndarray] = None

    def extract_features(
        self, readings: Dict[str, SensorReading]
    ) -> np.ndarray:
        """
        Extract features from a set of sensor readings.
        
        Args:
            readings: Dict of sensor_name → SensorReading
            
        Returns:
            Normalized feature vector (shape: [TARGET_FEATURES])
        """
        channel_data = {}
        for name, reading in readings.items():
            channel_data[name] = (
                reading.samples,
                reading.sample_rate,
                reading.sensor_type.value,
            )
        
        features = self.extractor.extract_multi_channel(channel_data)
        
        # Replace NaN/Inf
        features = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # Update running statistics
        self._update_stats(features)
        
        # Normalize using running statistics
        normalized = self._normalize(features)
        
        return normalized

    def extract_features_sequence(
        self, readings_list: List[Dict[str, SensorReading]]
    ) -> np.ndarray:
        """
        Extract features from a sequence of windows.
        Returns 2D array of shape [timesteps, features].
        """
        sequence = []
        for readings in readings_list:
            feats = self.extract_features(readings)
            sequence.append(feats)
        
        if not sequence:
            return np.zeros(
                (1, FeatureExtractor.TARGET_FEATURES), dtype=np.float32
            )
        
        return np.array(sequence, dtype=np.float32)

    def _update_stats(self, features: np.ndarray):
        """Update running mean and std for normalization."""
        self._feature_history.append(features.copy())
        if len(self._feature_history) > self._history_max:
            self._feature_history.pop(0)
        
        if len(self._feature_history) >= 5:
            stack = np.array(self._feature_history)
            self._running_mean = np.mean(stack, axis=0)
            self._running_std = np.std(stack, axis=0)
            self._running_std[self._running_std < 1e-8] = 1.0

    def _normalize(self, features: np.ndarray) -> np.ndarray:
        """Z-score normalize using running statistics."""
        if self._running_mean is not None and self._running_std is not None:
            normalized = (features - self._running_mean) / self._running_std
            return np.clip(normalized, -5.0, 5.0).astype(np.float32)
        return features

    def get_raw_features(
        self, readings: Dict[str, SensorReading]
    ) -> Dict[str, float]:
        """Get human-readable feature dict for dashboard display."""
        result = {}
        for name, reading in readings.items():
            samples = reading.samples
            result[f"{name}_rms"] = float(np.sqrt(np.mean(samples ** 2)))
            result[f"{name}_peak"] = float(np.max(np.abs(samples)))
            result[f"{name}_mean"] = float(np.mean(samples))
        return result

    def get_stats(self) -> dict:
        return {
            "history_length": len(self._feature_history),
            "has_normalization": self._running_mean is not None,
            "feature_count": FeatureExtractor.TARGET_FEATURES,
        }
