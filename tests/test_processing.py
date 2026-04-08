"""
NEXUS Test Suite — Processing Module
=====================================
Tests for feature extraction and signal processing.
"""

import sys
import pytest
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.processing.feature_extractor import FeatureExtractor
from src.processing.signal_processor import SignalProcessor
from src.acquisition.base_sensor import SensorReading, SensorType


class TestFeatureExtractor:
    """Tests for the FeatureExtractor class."""

    def setup_method(self):
        self.extractor = FeatureExtractor({"fft_size": 1024, "mel_bands": 40})

    def test_extract_returns_correct_shape(self):
        samples = np.random.randn(2000).astype(np.float32)
        features = self.extractor.extract(samples, 1000, "current")
        assert features.shape == (25,)
        assert features.dtype == np.float32

    def test_extract_multi_channel(self):
        channel_data = {
            "current": (np.random.randn(2000).astype(np.float32), 1000, "current"),
            "vibration": (np.random.randn(2000).astype(np.float32), 1000, "vibration"),
        }
        features = self.extractor.extract_multi_channel(channel_data)
        assert features.shape == (42,)

    def test_rms_calculation(self):
        # Pure sine wave: RMS = amplitude / sqrt(2)
        t = np.arange(1000) / 1000.0
        amplitude = 5.0
        sine = amplitude * np.sin(2 * np.pi * 50 * t).astype(np.float32)
        features = self.extractor.extract(sine, 1000, "current")
        expected_rms = amplitude / np.sqrt(2)
        assert abs(features[0] - expected_rms) < 0.5  # RMS is index 0

    def test_dominant_frequency(self):
        # 100 Hz sine wave should give dominant freq near 100 Hz
        t = np.arange(2000) / 2000.0
        sine = np.sin(2 * np.pi * 100 * t).astype(np.float32)
        features = self.extractor.extract(sine, 2000, "current")
        dominant = features[9]  # dominant_frequency is index 9
        assert abs(dominant - 100.0) < 20.0

    def test_silent_signal(self):
        silent = np.zeros(1000, dtype=np.float32)
        features = self.extractor.extract(silent, 1000, "current")
        assert features[0] < 0.01  # RMS near zero
        assert not np.any(np.isnan(features))

    def test_no_nan_in_features(self):
        for _ in range(10):
            samples = np.random.randn(2000).astype(np.float32)
            features = self.extractor.extract(samples, 1000, "vibration")
            assert not np.any(np.isnan(features)), "Features contain NaN"
            assert not np.any(np.isinf(features)), "Features contain Inf"


class TestSignalProcessor:
    """Tests for the SignalProcessor class."""

    def setup_method(self):
        self.processor = SignalProcessor({
            "window_size": 2.0,
            "window_overlap": 1.0,
            "fft_size": 1024,
            "mel_bands": 40,
        })

    def test_extract_features_from_readings(self):
        reading = SensorReading(
            sensor_name="test_current",
            sensor_type=SensorType.CURRENT,
            timestamp=0.0,
            samples=np.random.randn(2000).astype(np.float32),
            sample_rate=1000,
            duration=2.0,
        )
        features = self.processor.extract_features({"test_current": reading})
        assert features.shape == (42,)
        assert features.dtype == np.float32

    def test_normalization_develops_over_time(self):
        """After enough samples, normalization should be active."""
        for _ in range(10):
            reading = SensorReading(
                sensor_name="test",
                sensor_type=SensorType.VIBRATION,
                timestamp=0.0,
                samples=np.random.randn(2000).astype(np.float32),
                sample_rate=1000,
                duration=2.0,
            )
            self.processor.extract_features({"test": reading})

        assert self.processor._running_mean is not None
        assert self.processor._running_std is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
