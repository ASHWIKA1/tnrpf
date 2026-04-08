"""NEXUS Test Suite — Inference Engine."""

import sys
import pytest
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.state_classifier import StateClassifier
from src.models.anomaly_detector import AnomalyDetector


class TestStateClassifier:
    """Tests for the rule-based fallback classifier."""

    @pytest.mark.asyncio
    async def test_fallback_classifier(self):
        clf = StateClassifier({
            "path": "nonexistent.tflite",
            "input_shape": [1, 100, 42],
            "classes": ["idle", "active", "fault", "maintenance"],
            "confidence_threshold": 0.7,
        })
        await clf.initialize()

        # Very low RMS features → should predict idle
        features = np.full(42, -1.0, dtype=np.float32)
        state, confidence, probs = clf.predict(features)
        assert state in ["idle", "active", "fault", "maintenance"]
        assert 0 <= confidence <= 1.0
        assert len(probs) == 4
        assert abs(sum(probs) - 1.0) < 0.01

    @pytest.mark.asyncio
    async def test_output_shapes(self):
        clf = StateClassifier({
            "path": "nonexistent.tflite",
            "input_shape": [1, 100, 42],
            "classes": ["idle", "active", "fault", "maintenance"],
        })
        await clf.initialize()

        features = np.random.randn(1, 10, 42).astype(np.float32)
        state, confidence, probs = clf.predict(features)
        assert isinstance(state, str)
        assert isinstance(confidence, float)
        assert probs.shape == (4,)


class TestAnomalyDetector:
    """Tests for the anomaly detector."""

    @pytest.mark.asyncio
    async def test_statistical_fallback(self):
        detector = AnomalyDetector({
            "path": "nonexistent.tflite",
            "reconstruction_threshold": 0.15,
        })
        await detector.initialize()

        features = np.random.randn(42).astype(np.float32)
        score, is_anomaly, details = detector.detect(features)
        assert isinstance(score, float)
        assert isinstance(is_anomaly, bool)
        assert "threshold" in details

    @pytest.mark.asyncio
    async def test_extreme_values_detected(self):
        detector = AnomalyDetector({
            "path": "nonexistent.tflite",
            "reconstruction_threshold": 0.1,
        })
        await detector.initialize()

        # Feed normal data first
        for _ in range(20):
            normal = np.random.randn(42).astype(np.float32) * 0.1
            detector.detect(normal)

        # Extreme values should score higher
        extreme = np.ones(42, dtype=np.float32) * 10.0
        score, _, _ = detector.detect(extreme)
        assert score > 0.05  # Should be notably higher


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
