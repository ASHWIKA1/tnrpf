#!/usr/bin/env python3
"""
Synthetic Data Generator
========================
Generates labeled synthetic sensor data files for offline analysis,
model evaluation, and benchmarking.

Outputs CSV files with multi-modal sensor features and ground truth labels.

Usage:
    python -m scripts.generate_synthetic --duration 3600 --output data/synthetic/
"""

import sys
import csv
import time
import argparse
import logging
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.acquisition.simulator import (
    MachineStateManager, SignalGenerator, SimulatedMachineState
)
from src.processing.feature_extractor import FeatureExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nexus.synthetic")


def generate_synthetic_dataset(
    duration_seconds: int = 3600,
    output_dir: str = "data/synthetic",
    sample_rate: int = 1000,
    window_size: float = 2.0,
    machines: int = 3,
):
    """Generate a complete synthetic dataset."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    extractor = FeatureExtractor({"fft_size": 1024, "mel_bands": 40})
    n_windows = int(duration_seconds / window_size)

    logger.info(f"Generating {n_windows} windows × {machines} machines = {n_windows * machines} total samples")

    for m_idx in range(machines):
        machine_id = f"machine_{m_idx + 1:03d}"
        state_mgr = MachineStateManager(machine_id, seed=m_idx * 100)
        sig_gen = SignalGenerator(seed=m_idx * 100 + 1)

        csv_path = out_path / f"{machine_id}_data.csv"
        feature_names = extractor.get_feature_names()
        header = ["timestamp", "machine_id", "state"] + [f"f_{i}_{n}" for i, n in enumerate(feature_names)]

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            for w in range(n_windows):
                # Force state transitions at specific points for variety
                if w % 50 == 0 and w > 0:
                    state_mgr._transition()

                state = state_mgr.get_state()
                n_samples = int(sample_rate * window_size)

                # Generate signals
                current = sig_gen.generate_current(state, n_samples, sample_rate)
                vib_x = sig_gen.generate_vibration(state, n_samples, sample_rate, "x")

                # Extract features
                feat_cur = extractor.extract(current, sample_rate, "current")
                feat_vib = extractor.extract(vib_x, sample_rate, "vibration")

                combined = np.concatenate([feat_cur, feat_vib])
                if len(combined) < extractor.TARGET_FEATURES:
                    combined = np.pad(combined, (0, extractor.TARGET_FEATURES - len(combined)))
                else:
                    combined = combined[:extractor.TARGET_FEATURES]

                combined = np.nan_to_num(combined, nan=0.0, posinf=1e6, neginf=-1e6)

                timestamp = time.time() + w * window_size
                row = [timestamp, machine_id, state.value] + combined.tolist()
                writer.writerow(row)

                if (w + 1) % 100 == 0:
                    logger.info(f"  [{machine_id}] {w + 1}/{n_windows} windows generated")

        logger.info(f"✅ {machine_id}: {n_windows} samples → {csv_path}")

    # Generate summary stats
    logger.info(f"\nDataset generated at {out_path}")
    logger.info(f"  Total samples: {n_windows * machines}")
    logger.info(f"  Features per sample: {extractor.TARGET_FEATURES}")
    logger.info(f"  Window size: {window_size}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NEXUS Synthetic Data Generator")
    parser.add_argument("--duration", type=int, default=3600, help="Duration in seconds")
    parser.add_argument("--output", type=str, default="data/synthetic", help="Output directory")
    parser.add_argument("--machines", type=int, default=3, help="Number of machines")
    args = parser.parse_args()

    generate_synthetic_dataset(
        duration_seconds=args.duration,
        output_dir=args.output,
        machines=args.machines,
    )
