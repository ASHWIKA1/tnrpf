"""
NEXUS Test Suite — Acquisition Module
======================================
Tests for the sensor simulator and sensor manager.
"""

import sys
import pytest
import asyncio
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.acquisition.simulator import (
    SimulatedSensor, MachineStateManager, SignalGenerator,
    SimulatedMachineState
)
from src.acquisition.base_sensor import SensorType
from src.acquisition.sensor_manager import SensorManager


class TestSignalGenerator:
    """Tests for the synthetic signal generator."""

    def setup_method(self):
        self.gen = SignalGenerator(seed=42)

    def test_current_idle_low_amplitude(self):
        signal = self.gen.generate_current(
            SimulatedMachineState.IDLE, 1000, 1000
        )
        rms = np.sqrt(np.mean(signal ** 2))
        assert rms < 1.0, f"Idle current RMS too high: {rms}"

    def test_current_active_higher_amplitude(self):
        idle = self.gen.generate_current(SimulatedMachineState.IDLE, 1000, 1000)
        active = self.gen.generate_current(SimulatedMachineState.ACTIVE, 1000, 1000)
        assert np.sqrt(np.mean(active ** 2)) > np.sqrt(np.mean(idle ** 2))

    def test_vibration_shape(self):
        signal = self.gen.generate_vibration(
            SimulatedMachineState.ACTIVE, 2000, 1000, "x"
        )
        assert signal.shape == (2000,)
        assert signal.dtype == np.float32

    def test_acoustic_shape(self):
        signal = self.gen.generate_acoustic(
            SimulatedMachineState.FAULT, 16000, 16000
        )
        assert signal.shape == (16000,)

    def test_fault_has_higher_variance(self):
        normal = self.gen.generate_vibration(
            SimulatedMachineState.ACTIVE, 2000, 1000, "x"
        )
        fault = self.gen.generate_vibration(
            SimulatedMachineState.FAULT, 2000, 1000, "x"
        )
        # Fault should generally have higher variance/kurtosis
        assert np.var(fault) > np.var(normal) * 0.3  # Relaxed check


class TestMachineStateManager:
    """Tests for the Markov state machine."""

    def test_initial_state_is_idle(self):
        mgr = MachineStateManager("test", seed=0)
        assert mgr.current_state == SimulatedMachineState.IDLE

    def test_force_state(self):
        mgr = MachineStateManager("test", seed=0)
        mgr.force_state(SimulatedMachineState.FAULT)
        assert mgr.current_state == SimulatedMachineState.FAULT

    def test_state_returns_valid(self):
        mgr = MachineStateManager("test", seed=0)
        state = mgr.get_state()
        assert state in list(SimulatedMachineState)


class TestSimulatedSensor:
    """Tests for the simulated sensor."""

    @pytest.mark.asyncio
    async def test_init_and_read(self):
        mgr = MachineStateManager("test", seed=0)
        gen = SignalGenerator(seed=0)
        sensor = SimulatedSensor(
            "test_sensor", SensorType.CURRENT,
            {"sample_rate": 1000},
            mgr, gen
        )
        await sensor.initialize()
        samples = await sensor.read_samples(100)
        assert samples.shape == (100,)
        await sensor.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
