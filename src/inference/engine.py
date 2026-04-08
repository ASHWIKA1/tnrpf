"""
Inference Engine
================
Manages ML model lifecycle and real-time predictions.
Includes state smoothing, confidence tracking, and alert generation.
"""

import numpy as np
import logging
import time
import asyncio
from typing import Dict, Optional, List, Tuple
from collections import deque

from src.models.state_classifier import StateClassifier
from src.models.anomaly_detector import AnomalyDetector

logger = logging.getLogger("nexus.inference")


class InferenceEngine:
    """
    Real-time inference engine combining state classification
    and anomaly detection with temporal smoothing.
    """

    def __init__(self, models_config: dict, inference_config: dict,
                 calibration_config: dict):
        self.models_config = models_config
        self.inference_config = inference_config
        self.calibration_config = calibration_config
        
        self.classifier = StateClassifier(models_config.get("state_classifier", {}))
        self.anomaly_detector = AnomalyDetector(models_config.get("anomaly_detector", {}))
        
        # State smoothing window per machine
        self._state_history: Dict[str, deque] = {}
        self._smooth_window = inference_config.get("state_smoothing_window", 5)
        
        # Feature history for sequence-based classification
        self._feature_history: Dict[str, deque] = {}
        self._sequence_len = models_config.get("state_classifier", {}).get(
            "input_shape", [1, 100, 42]
        )[1]
        
        # Performance tracking
        self._inference_times: deque = deque(maxlen=100)
        self._prediction_count = 0
        
        # Alert state per machine
        self._alert_state: Dict[str, dict] = {}
        self._last_state: Dict[str, str] = {}

    async def initialize(self):
        """Initialize ML models."""
        await self.classifier.initialize()
        await self.anomaly_detector.initialize()
        logger.info("Inference engine initialized")

    async def predict(
        self, machine_id: str, features: np.ndarray
    ) -> dict:
        """
        Run inference for a machine.
        
        Args:
            machine_id: Machine identifier
            features: Feature vector from signal processor [42]
            
        Returns:
            Dict with state, confidence, anomaly_score, and optional alert
        """
        start_time = time.monotonic()
        self._prediction_count += 1
        
        # Initialize per-machine history
        if machine_id not in self._feature_history:
            self._feature_history[machine_id] = deque(maxlen=self._sequence_len)
            self._state_history[machine_id] = deque(maxlen=self._smooth_window)
            self._alert_state[machine_id] = {"active": False, "type": None, "since": None}
            self._last_state[machine_id] = "unknown"
        
        # Append feature to sequence
        self._feature_history[machine_id].append(features)
        
        # Build sequence for classifier
        feature_seq = np.array(list(self._feature_history[machine_id]))
        if len(feature_seq.shape) == 1:
            feature_seq = feature_seq[np.newaxis, :]
        feature_seq_3d = feature_seq[np.newaxis, :, :]
        
        # --- Classification ---
        state, confidence, probs = self.classifier.predict(feature_seq_3d)
        
        # --- Anomaly Detection ---
        anomaly_score, is_anomaly, anomaly_details = self.anomaly_detector.detect(features)
        
        # --- State Smoothing ---
        self._state_history[machine_id].append((state, confidence))
        smoothed_state, smoothed_conf = self._smooth_state(machine_id)
        
        # --- Alert Generation ---
        alert = self._check_alerts(
            machine_id, smoothed_state, smoothed_conf,
            anomaly_score, is_anomaly, anomaly_details
        )
        
        # Track performance
        elapsed = (time.monotonic() - start_time) * 1000
        self._inference_times.append(elapsed)
        
        self._last_state[machine_id] = smoothed_state
        
        result = {
            "machine_id": machine_id,
            "state": smoothed_state,
            "raw_state": state,
            "confidence": float(smoothed_conf),
            "probabilities": {
                cls: float(p)
                for cls, p in zip(self.classifier.classes, probs)
            },
            "anomaly_score": float(anomaly_score),
            "is_anomaly": is_anomaly,
            "anomaly_details": anomaly_details,
            "inference_time_ms": round(elapsed, 2),
            "timestamp": time.time(),
        }
        
        if alert:
            result["alert"] = alert
        
        return result

    def _smooth_state(self, machine_id: str) -> Tuple[str, float]:
        """Apply majority voting over recent predictions."""
        history = self._state_history[machine_id]
        if not history:
            return "unknown", 0.0
        
        # Weighted majority vote (more recent = higher weight)
        votes: Dict[str, float] = {}
        n = len(history)
        for i, (state, conf) in enumerate(history):
            weight = (i + 1) / n  # Linear weight
            votes[state] = votes.get(state, 0) + weight * conf
        
        best_state = max(votes, key=votes.get)
        total_weight = sum(votes.values())
        best_conf = votes[best_state] / total_weight if total_weight > 0 else 0
        
        return best_state, float(best_conf)

    def _check_alerts(
        self, machine_id: str, state: str, confidence: float,
        anomaly_score: float, is_anomaly: bool, anomaly_details: dict
    ) -> Optional[dict]:
        """Generate alerts based on state and anomaly detection."""
        alert_info = self._alert_state[machine_id]
        prev_state = self._last_state.get(machine_id, "unknown")
        now = time.time()
        
        # Fault state alert
        if state == "fault" and prev_state != "fault":
            return {
                "type": "fault_detected",
                "severity": "critical",
                "message": f"Machine {machine_id} entered FAULT state (confidence: {confidence:.1%})",
                "machine_id": machine_id,
                "timestamp": now,
                "details": {"anomaly_score": anomaly_score},
            }
        
        # Anomaly alert (potential predictive maintenance)
        if is_anomaly and not alert_info.get("active"):
            trend = anomaly_details.get("trend", "stable")
            severity = "warning" if trend == "increasing" else "info"
            self._alert_state[machine_id] = {
                "active": True, "type": "anomaly", "since": now
            }
            return {
                "type": "anomaly_detected",
                "severity": severity,
                "message": (
                    f"Anomalous behavior detected on {machine_id} "
                    f"(score: {anomaly_score:.3f}, trend: {trend})"
                ),
                "machine_id": machine_id,
                "timestamp": now,
                "details": anomaly_details,
            }
        
        # Clear anomaly alert
        if not is_anomaly and alert_info.get("active"):
            self._alert_state[machine_id] = {"active": False, "type": None, "since": None}
        
        return None

    def get_stats(self) -> dict:
        times = list(self._inference_times)
        return {
            "total_predictions": self._prediction_count,
            "avg_inference_ms": float(np.mean(times)) if times else 0,
            "max_inference_ms": float(np.max(times)) if times else 0,
            "p95_inference_ms": float(np.percentile(times, 95)) if times else 0,
            "classifier_stats": {
                "has_model": self.classifier._interpreter is not None,
                "classes": self.classifier.classes,
            },
            "anomaly_stats": self.anomaly_detector.get_stats(),
        }
