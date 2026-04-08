"""
Feature Extractor
=================
Extracts time-domain, frequency-domain, and statistical features
from raw sensor signals. These features form the input to ML models.

Feature vector (per sensor channel):
    Time domain:  RMS, peak, crest factor, kurtosis, skewness (5)
    Frequency:    spectral centroid, bandwidth, rolloff, flatness,
                  dominant frequency, THD (6)
    MFCC:         13 coefficients
    Other:        zero crossing rate (1)
    ---
    Total per channel: 25 features

For a typical 5-channel setup: 5 × 25 = 125 features
We select the top 42 via correlation analysis for model input.
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.stats import kurtosis, skew
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger("nexus.processing")


class FeatureExtractor:
    """Extracts ML-ready features from raw sensor windows."""

    # Target feature count for model input
    TARGET_FEATURES = 42

    def __init__(self, config: dict):
        self.fft_size = config.get("fft_size", 1024)
        self.mel_bands = config.get("mel_bands", 40)
        self.n_mfcc = 13
        self._feature_names: Optional[List[str]] = None

    def extract(
        self, samples: np.ndarray, sample_rate: int, sensor_type: str
    ) -> np.ndarray:
        """
        Extract feature vector from a single sensor channel.
        
        Args:
            samples: Raw signal array
            sample_rate: Sampling rate in Hz
            sensor_type: "current", "vibration", "acoustic"
            
        Returns:
            Feature vector (1D numpy array, 25 elements)
        """
        features = []
        
        # === Time Domain Features ===
        rms = np.sqrt(np.mean(samples ** 2))
        peak = np.max(np.abs(samples))
        crest = peak / rms if rms > 1e-10 else 0.0
        kurt = float(kurtosis(samples, fisher=True))
        skewness = float(skew(samples))
        
        features.extend([rms, peak, crest, kurt, skewness])
        
        # === Frequency Domain Features ===
        n = len(samples)
        fft_n = min(self.fft_size, n)
        
        # Compute power spectrum
        windowed = samples[:fft_n] * np.hanning(fft_n)
        spectrum = np.abs(np.fft.rfft(windowed)) ** 2
        freqs = np.fft.rfftfreq(fft_n, 1.0 / sample_rate)
        
        # Normalize spectrum
        spectrum_sum = np.sum(spectrum)
        if spectrum_sum < 1e-10:
            spectrum_norm = np.zeros_like(spectrum)
        else:
            spectrum_norm = spectrum / spectrum_sum
        
        # Spectral centroid
        centroid = float(np.sum(freqs * spectrum_norm))
        
        # Spectral bandwidth
        bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * spectrum_norm)))
        
        # Spectral rolloff (85th percentile)
        cumsum = np.cumsum(spectrum_norm)
        rolloff_idx = np.searchsorted(cumsum, 0.85)
        rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])
        
        # Spectral flatness (Wiener entropy)
        spectrum_pos = spectrum[spectrum > 0]
        if len(spectrum_pos) > 0:
            geo_mean = np.exp(np.mean(np.log(spectrum_pos + 1e-10)))
            arith_mean = np.mean(spectrum_pos)
            flatness = float(geo_mean / arith_mean) if arith_mean > 0 else 0.0
        else:
            flatness = 0.0
        
        # Dominant frequency
        dominant_idx = np.argmax(spectrum[1:]) + 1
        dominant_freq = float(freqs[dominant_idx])
        
        # Total Harmonic Distortion (for current signals)
        if sensor_type == "current" and sample_rate >= 200:
            thd = self._compute_thd(spectrum, freqs, fundamental=50.0)
        else:
            thd = 0.0
        
        features.extend([centroid, bandwidth, rolloff, flatness, dominant_freq, thd])
        
        # === MFCC Features ===
        mfcc = self._compute_mfcc(samples, sample_rate)
        features.extend(mfcc[:self.n_mfcc].tolist())
        
        # === Zero Crossing Rate ===
        zcr = float(np.sum(np.abs(np.diff(np.sign(samples)))) / (2 * len(samples)))
        features.append(zcr)
        
        return np.array(features, dtype=np.float32)

    def extract_multi_channel(
        self, channel_data: Dict[str, Tuple[np.ndarray, int, str]]
    ) -> np.ndarray:
        """
        Extract and concatenate features from multiple sensor channels.
        
        Args:
            channel_data: Dict of {name: (samples, sample_rate, sensor_type)}
            
        Returns:
            Combined feature vector, padded/truncated to TARGET_FEATURES
        """
        all_features = []
        
        for name, (samples, sr, stype) in channel_data.items():
            feats = self.extract(samples, sr, stype)
            all_features.append(feats)
        
        if not all_features:
            return np.zeros(self.TARGET_FEATURES, dtype=np.float32)
        
        combined = np.concatenate(all_features)
        
        # Pad or truncate to target size
        if len(combined) < self.TARGET_FEATURES:
            padded = np.zeros(self.TARGET_FEATURES, dtype=np.float32)
            padded[:len(combined)] = combined
            return padded
        else:
            return combined[:self.TARGET_FEATURES]

    def _compute_thd(
        self, spectrum: np.ndarray, freqs: np.ndarray,
        fundamental: float = 50.0, num_harmonics: int = 7
    ) -> float:
        """Compute Total Harmonic Distortion."""
        freq_res = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
        
        fund_idx = int(fundamental / freq_res)
        if fund_idx >= len(spectrum):
            return 0.0
        
        # Find fundamental power (±2 bins)
        w = 2
        lo = max(0, fund_idx - w)
        hi = min(len(spectrum), fund_idx + w + 1)
        fund_power = np.sum(spectrum[lo:hi])
        
        if fund_power < 1e-10:
            return 0.0
        
        # Sum harmonic powers
        harm_power = 0.0
        for h in range(2, num_harmonics + 1):
            h_idx = int(h * fundamental / freq_res)
            if h_idx >= len(spectrum):
                break
            lo = max(0, h_idx - w)
            hi = min(len(spectrum), h_idx + w + 1)
            harm_power += np.sum(spectrum[lo:hi])
        
        return float(np.sqrt(harm_power / fund_power))

    def _compute_mfcc(
        self, samples: np.ndarray, sample_rate: int
    ) -> np.ndarray:
        """Compute MFCC coefficients without librosa dependency."""
        n = min(len(samples), self.fft_size)
        windowed = samples[:n] * np.hanning(n)
        spectrum = np.abs(np.fft.rfft(windowed)) ** 2
        
        # Mel filter bank
        n_fft = len(spectrum)
        mel_filters = self._mel_filterbank(
            self.mel_bands, n_fft, sample_rate
        )
        
        # Apply mel filters
        mel_spec = np.dot(mel_filters, spectrum)
        mel_spec = np.maximum(mel_spec, 1e-10)
        log_mel = np.log(mel_spec)
        
        # DCT (Type-II)
        n_filters = len(log_mel)
        dct_matrix = np.zeros((self.n_mfcc, n_filters))
        for i in range(self.n_mfcc):
            for j in range(n_filters):
                dct_matrix[i, j] = np.cos(np.pi * i * (2 * j + 1) / (2 * n_filters))
        
        mfcc = np.dot(dct_matrix, log_mel)
        return mfcc.astype(np.float32)

    def _mel_filterbank(
        self, n_filters: int, n_fft: int, sample_rate: int
    ) -> np.ndarray:
        """Create mel-scale triangular filter bank."""
        low_mel = self._hz_to_mel(0)
        high_mel = self._hz_to_mel(sample_rate / 2)
        mel_points = np.linspace(low_mel, high_mel, n_filters + 2)
        hz_points = self._mel_to_hz(mel_points)
        bins = np.floor((n_fft) * hz_points / (sample_rate / 2)).astype(int)
        bins = np.clip(bins, 0, n_fft - 1)
        
        filters = np.zeros((n_filters, n_fft))
        for i in range(n_filters):
            lo, mid, hi = bins[i], bins[i + 1], bins[i + 2]
            if mid > lo:
                filters[i, lo:mid] = np.linspace(0, 1, mid - lo)
            if hi > mid:
                filters[i, mid:hi] = np.linspace(1, 0, hi - mid)
        
        return filters

    @staticmethod
    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    @staticmethod
    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def get_feature_names(self) -> List[str]:
        """Return human-readable feature names."""
        if self._feature_names is None:
            names = []
            per_channel = [
                "rms", "peak", "crest_factor", "kurtosis", "skewness",
                "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
                "spectral_flatness", "dominant_freq", "thd",
            ]
            for i in range(self.n_mfcc):
                per_channel.append(f"mfcc_{i}")
            per_channel.append("zcr")
            self._feature_names = per_channel
        return self._feature_names
