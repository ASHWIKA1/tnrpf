"""
Anomaly Detector — Autoencoder Model
=====================================
Unsupervised anomaly detection using a lightweight autoencoder.
Learns to reconstruct "normal" feature patterns. High reconstruction
error indicates anomalous machine behavior.

Architecture:
    Encoder: Dense(42) → Dense(24,ReLU) → Dense(12,ReLU) → Dense(6,ReLU)
    Decoder: Dense(6) → Dense(12,ReLU) → Dense(24,ReLU) → Dense(42,sigmoid)

    Bottleneck = 6 dimensions (captures essential machine signature)

Model size: ~50KB (quantized TFLite)
"""

import numpy as np
import logging
import time
from pathlib import Path
from typing import Optional, Tuple
from collections import deque

logger = logging.getLogger("nexus.models.anomaly")

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False

try:
    import tflite_runtime.interpreter as tflite
    HAS_TFLITE = True
except ImportError:
    HAS_TFLITE = False


def build_anomaly_model(n_features: int = 42) -> "tf.keras.Model":
    """Build autoencoder for anomaly detection."""
    if not HAS_TF:
        raise ImportError("TensorFlow required for model building")
    
    encoder_input = tf.keras.layers.Input(shape=(n_features,))
    x = tf.keras.layers.Dense(24, activation="relu")(encoder_input)
    x = tf.keras.layers.Dense(12, activation="relu")(x)
    encoded = tf.keras.layers.Dense(6, activation="relu")(x)
    
    x = tf.keras.layers.Dense(12, activation="relu")(encoded)
    x = tf.keras.layers.Dense(24, activation="relu")(x)
    decoded = tf.keras.layers.Dense(n_features, activation="linear")(x)
    
    autoencoder = tf.keras.Model(encoder_input, decoded, name="anomaly_ae")
    autoencoder.compile(optimizer="adam", loss="mse")
    
    return autoencoder


class AnomalyDetector:
    """
    Anomaly detection using autoencoder reconstruction error.
    
    Uses adaptive thresholding via exponential moving average (EMA)
    to adjust sensitivity based on the machine's baseline behavior.
    """

    def __init__(self, config: dict):
        self.config = config
        self.model_path = config.get("path", "models/anomaly_detector.tflite")
        self.input_shape = tuple(config.get("input_shape", [1, 42]))
        self.base_threshold = config.get("reconstruction_threshold", 0.15)
        self.ema_alpha = config.get("ema_alpha", 0.1)
        
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        
        # Adaptive threshold
        self._ema_error = 0.0
        self._ema_error_sq = 0.0
        self._threshold = self.base_threshold
        self._initialized = False
        
        # History for trend analysis
        self._error_history = deque(maxlen=300)
        self._anomaly_count = 0
        self._total_count = 0

    async def initialize(self) -> bool:
        model_file = Path(self.model_path)
        if model_file.exists():
            return self._load_tflite(model_file)
        else:
            logger.warning(f"Anomaly model not found at {model_file}, using statistical fallback")
            return True

    def _load_tflite(self, path: Path) -> bool:
        try:
            if HAS_TFLITE:
                self._interpreter = tflite.Interpreter(model_path=str(path))
            elif HAS_TF:
                self._interpreter = tf.lite.Interpreter(model_path=str(path))
            else:
                return True  # Use fallback
            
            self._interpreter.allocate_tensors()
            self._input_details = self._interpreter.get_input_details()
            self._output_details = self._interpreter.get_output_details()
            logger.info(f"Anomaly detector loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load anomaly model: {e}")
            return True  # Use fallback

    def detect(self, features: np.ndarray) -> Tuple[float, bool, dict]:
        """
        Detect anomalies in the feature vector.
        
        Args:
            features: Normalized feature vector [42] or [1, 42]
            
        Returns:
            (anomaly_score, is_anomaly, details_dict)
        """
        self._total_count += 1
        
        if self._interpreter is not None:
            score = self._compute_reconstruction_error(features)
        else:
            score = self._compute_statistical_score(features)
        
        # Update adaptive threshold
        self._update_threshold(score)
        
        is_anomaly = score > self._threshold
        if is_anomaly:
            self._anomaly_count += 1
        
        self._error_history.append(score)
        
        # Compute trend
        trend = self._compute_trend()
        
        details = {
            "anomaly_score": float(score),
            "threshold": float(self._threshold),
            "is_anomaly": is_anomaly,
            "trend": trend,
            "anomaly_rate": self._anomaly_count / max(1, self._total_count),
            "ema_error": float(self._ema_error),
        }
        
        return float(score), is_anomaly, details

    def _compute_reconstruction_error(self, features: np.ndarray) -> float:
        """Compute autoencoder reconstruction error."""
        input_data = features.astype(np.float32)
        if len(input_data.shape) == 1:
            input_data = input_data[np.newaxis, :]
        
        # Pad/truncate
        expected = self._input_details[0]["shape"]
        if input_data.shape[-1] < expected[-1]:
            pad = expected[-1] - input_data.shape[-1]
            input_data = np.pad(input_data, ((0,0),(0,pad)), mode="constant")
        elif input_data.shape[-1] > expected[-1]:
            input_data = input_data[:, :expected[-1]]
        
        self._interpreter.set_tensor(self._input_details[0]["index"], input_data)
        self._interpreter.invoke()
        
        output = self._interpreter.get_tensor(self._output_details[0]["index"])[0]
        error = np.mean((input_data[0] - output) ** 2)
        return float(error)

    def _compute_statistical_score(self, features: np.ndarray) -> float:
        """Statistical fallback: Mahalanobis-like distance."""
        if len(features.shape) > 1:
            features = features[-1]
        
        # Use feature magnitude as a simple anomaly proxy
        magnitude = np.sqrt(np.mean(features ** 2))
        
        # Features are z-normalized, so values > 3 std are unusual
        extreme_count = np.sum(np.abs(features) > 2.5)
        extreme_ratio = extreme_count / max(1, len(features))
        
        score = 0.3 * min(magnitude / 3.0, 1.0) + 0.7 * extreme_ratio
        return float(score)

    def _update_threshold(self, score: float):
        """Update adaptive threshold using EMA."""
        if not self._initialized:
            self._ema_error = score
            self._ema_error_sq = score ** 2
            self._initialized = True
            self._threshold = max(self.base_threshold, score * 3.0)
        else:
            alpha = self.ema_alpha
            self._ema_error = alpha * score + (1 - alpha) * self._ema_error
            self._ema_error_sq = alpha * (score ** 2) + (1 - alpha) * self._ema_error_sq
            
            std = np.sqrt(max(0, self._ema_error_sq - self._ema_error ** 2))
            self._threshold = max(
                self.base_threshold,
                self._ema_error + 3.0 * std
            )

    def _compute_trend(self) -> str:
        """Analyze error trend: stable, increasing, decreasing."""
        if len(self._error_history) < 20:
            return "initializing"
        
        recent = list(self._error_history)
        half = len(recent) // 2
        first_half_mean = np.mean(recent[:half])
        second_half_mean = np.mean(recent[half:])
        
        ratio = second_half_mean / max(first_half_mean, 1e-10)
        
        if ratio > 1.3:
            return "increasing"
        elif ratio < 0.7:
            return "decreasing"
        return "stable"

    def get_stats(self) -> dict:
        return {
            "total_predictions": self._total_count,
            "anomaly_count": self._anomaly_count,
            "anomaly_rate": self._anomaly_count / max(1, self._total_count),
            "current_threshold": float(self._threshold),
            "ema_error": float(self._ema_error),
            "trend": self._compute_trend(),
            "has_model": self._interpreter is not None,
        }
