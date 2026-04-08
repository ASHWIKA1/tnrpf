"""
State Classifier — CNN-LSTM Model
==================================
Lightweight CNN-LSTM architecture for machine state classification.
Designed for edge deployment with TFLite quantization.

Architecture:
    Input: [batch, timesteps=100, features=42]
    → Conv1D(32, 5) → BatchNorm → ReLU → MaxPool
    → Conv1D(64, 3) → BatchNorm → ReLU → MaxPool
    → LSTM(64) → Dropout(0.3)
    → Dense(32) → ReLU → Dropout(0.2)
    → Dense(4, softmax)
    
    Output: [idle, active, fault, maintenance] probabilities

Model size: ~250KB (quantized TFLite)
Inference time: ~15ms on RPi4 CPU
"""

import numpy as np
import logging
from pathlib import Path
from typing import Optional, Tuple, List

logger = logging.getLogger("nexus.models.classifier")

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


STATE_CLASSES = ["idle", "active", "fault", "maintenance"]


def build_classifier_model(
    timesteps: int = 100,
    n_features: int = 42,
    n_classes: int = 4,
) -> "tf.keras.Model":
    """Build the CNN-LSTM classifier architecture."""
    if not HAS_TF:
        raise ImportError("TensorFlow required for model building")
    
    model = tf.keras.Sequential([
        # Input
        tf.keras.layers.Input(shape=(timesteps, n_features)),
        
        # CNN Block 1
        tf.keras.layers.Conv1D(32, kernel_size=5, padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        
        # CNN Block 2
        tf.keras.layers.Conv1D(64, kernel_size=3, padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        
        # LSTM
        tf.keras.layers.LSTM(64, return_sequences=False),
        tf.keras.layers.Dropout(0.3),
        
        # Dense classifier
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    return model


class StateClassifier:
    """
    Machine state classifier using TFLite for edge inference.
    Falls back to full TensorFlow if TFLite runtime is unavailable.
    """

    def __init__(self, config: dict):
        self.config = config
        self.model_path = config.get("path", "models/state_classifier.tflite")
        self.input_shape = tuple(config.get("input_shape", [1, 100, 42]))
        self.classes = config.get("classes", STATE_CLASSES)
        self.confidence_threshold = config.get("confidence_threshold", 0.7)
        self.use_coral = config.get("use_coral", False)
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        self._tf_model = None  # Fallback

    async def initialize(self) -> bool:
        """Load the TFLite model or create a new one."""
        model_file = Path(self.model_path)
        
        if model_file.exists():
            return self._load_tflite(model_file)
        else:
            logger.warning(f"Model not found at {model_file}, creating default model")
            return self._create_default_model()

    def _load_tflite(self, path: Path) -> bool:
        """Load a quantized TFLite model."""
        try:
            if HAS_TFLITE:
                if self.use_coral:
                    try:
                        from tflite_runtime.interpreter import load_delegate
                        self._interpreter = tflite.Interpreter(
                            model_path=str(path),
                            experimental_delegates=[load_delegate("libedgetpu.so.1")],
                        )
                        logger.info("Loaded model with Coral TPU delegate")
                    except Exception:
                        self._interpreter = tflite.Interpreter(model_path=str(path))
                        logger.info("Coral TPU not available, using CPU")
                else:
                    self._interpreter = tflite.Interpreter(model_path=str(path))
            elif HAS_TF:
                self._interpreter = tf.lite.Interpreter(model_path=str(path))
            else:
                logger.error("Neither TFLite runtime nor TensorFlow available")
                return self._create_default_model()
            
            self._interpreter.allocate_tensors()
            self._input_details = self._interpreter.get_input_details()
            self._output_details = self._interpreter.get_output_details()
            
            logger.info(f"State classifier loaded from {path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return self._create_default_model()

    def _create_default_model(self) -> bool:
        """Create a rule-based fallback classifier."""
        logger.info("Using rule-based fallback classifier (train models to upgrade)")
        self._interpreter = None
        return True

    def predict(self, features: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Predict machine state from features.
        
        Args:
            features: Feature vector [1, timesteps, n_features] or [1, n_features]
            
        Returns:
            (state_name, confidence, all_probabilities)
        """
        if self._interpreter is not None:
            return self._predict_tflite(features)
        else:
            return self._predict_rules(features)

    def _predict_tflite(self, features: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """Run inference using TFLite interpreter."""
        # Reshape input to match model expectation
        expected_shape = self._input_details[0]["shape"]
        input_data = features.astype(np.float32)
        
        if input_data.shape != tuple(expected_shape):
            # Try to reshape
            if len(input_data.shape) == 1:
                # Single feature vector → repeat to fill timesteps
                timesteps = expected_shape[1]
                input_data = np.tile(input_data, (timesteps, 1))
                input_data = input_data[np.newaxis, :, :]
            elif len(input_data.shape) == 2:
                input_data = input_data[np.newaxis, :, :]
            
            # Pad/truncate timesteps
            if input_data.shape[1] < expected_shape[1]:
                pad_width = expected_shape[1] - input_data.shape[1]
                input_data = np.pad(
                    input_data, ((0, 0), (0, pad_width), (0, 0)),
                    mode="edge"
                )
            elif input_data.shape[1] > expected_shape[1]:
                input_data = input_data[:, :expected_shape[1], :]
            
            # Pad/truncate features
            if input_data.shape[2] < expected_shape[2]:
                pad_width = expected_shape[2] - input_data.shape[2]
                input_data = np.pad(
                    input_data, ((0, 0), (0, 0), (0, pad_width)),
                    mode="constant"
                )
            elif input_data.shape[2] > expected_shape[2]:
                input_data = input_data[:, :, :expected_shape[2]]
        
        self._interpreter.set_tensor(
            self._input_details[0]["index"], input_data
        )
        self._interpreter.invoke()
        
        probs = self._interpreter.get_tensor(self._output_details[0]["index"])[0]
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        
        state = self.classes[pred_idx] if confidence >= self.confidence_threshold else "unknown"
        
        return state, confidence, probs

    def _predict_rules(self, features: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """Rule-based fallback using feature thresholds."""
        if len(features.shape) == 3:
            feat = features[0, -1, :]  # Last timestep
        elif len(features.shape) == 2:
            feat = features[-1, :]
        else:
            feat = features
        
        # Use RMS (index 0) and spectral features for classification
        rms = feat[0] if len(feat) > 0 else 0
        peak = feat[1] if len(feat) > 1 else 0
        crest = feat[2] if len(feat) > 2 else 0
        kurt = feat[3] if len(feat) > 3 else 0
        
        probs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        
        if rms < -0.5:  # Below mean (normalized) → likely idle
            probs = np.array([0.8, 0.1, 0.05, 0.05])
        elif rms > 0.5:  # Above mean → active or fault
            if kurt > 2.0 or crest > 2.0:  # High kurtosis → fault
                probs = np.array([0.05, 0.15, 0.7, 0.1])
            else:
                probs = np.array([0.05, 0.8, 0.1, 0.05])
        elif -0.3 < rms < 0.3 and peak < 0:
            probs = np.array([0.15, 0.1, 0.05, 0.7])
        
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        state = self.classes[pred_idx]
        
        return state, confidence, probs
