"""
Sensor Simulator
================
Generates realistic synthetic multi-modal sensor data for testing
without hardware. Models real physical phenomena:

- Current: AC waveform with harmonics, startup transients, load variations
- Vibration: Mechanical resonances, bearing defect signatures, imbalance
- Acoustic: Machine noise profiles, spectral characteristics per state
- Voltage: Mains voltage with sags, swells, and harmonics

Each machine state (idle, active, fault, maintenance) has distinct
signal characteristics that the ML models learn to distinguish.
"""

import numpy as np
import time
import asyncio
import logging
from typing import Optional, Dict, Tuple
from enum import Enum

from src.acquisition.base_sensor import (
    BaseSensor, SensorType, SensorStatus, SensorReading
)

logger = logging.getLogger("nexus.acquisition.simulator")


class SimulatedMachineState(Enum):
    IDLE = "idle"
    ACTIVE = "active"
    FAULT = "fault"
    MAINTENANCE = "maintenance"


class MachineStateManager:
    """
    Manages simulated machine state transitions with realistic timing.
    Uses a Markov chain to model state transitions.
    """

    # Transition probability matrix [from_state][to_state]
    TRANSITION_PROBS = {
        SimulatedMachineState.IDLE: {
            SimulatedMachineState.IDLE: 0.85,
            SimulatedMachineState.ACTIVE: 0.12,
            SimulatedMachineState.FAULT: 0.01,
            SimulatedMachineState.MAINTENANCE: 0.02,
        },
        SimulatedMachineState.ACTIVE: {
            SimulatedMachineState.IDLE: 0.08,
            SimulatedMachineState.ACTIVE: 0.88,
            SimulatedMachineState.FAULT: 0.02,
            SimulatedMachineState.MAINTENANCE: 0.02,
        },
        SimulatedMachineState.FAULT: {
            SimulatedMachineState.IDLE: 0.20,
            SimulatedMachineState.ACTIVE: 0.05,
            SimulatedMachineState.FAULT: 0.55,
            SimulatedMachineState.MAINTENANCE: 0.20,
        },
        SimulatedMachineState.MAINTENANCE: {
            SimulatedMachineState.IDLE: 0.30,
            SimulatedMachineState.ACTIVE: 0.05,
            SimulatedMachineState.FAULT: 0.05,
            SimulatedMachineState.MAINTENANCE: 0.60,
        },
    }

    # Minimum duration in each state (seconds)
    MIN_DURATION = {
        SimulatedMachineState.IDLE: 10,
        SimulatedMachineState.ACTIVE: 20,
        SimulatedMachineState.FAULT: 5,
        SimulatedMachineState.MAINTENANCE: 15,
    }

    def __init__(self, machine_id: str, seed: Optional[int] = None):
        self.machine_id = machine_id
        self.rng = np.random.RandomState(seed)
        self.current_state = SimulatedMachineState.IDLE
        self._state_start_time = time.time()
        self._sub_state_phase = 0.0  # For intra-state variations

    def get_state(self) -> SimulatedMachineState:
        """Get current state, potentially transitioning."""
        now = time.time()
        elapsed = now - self._state_start_time
        min_dur = self.MIN_DURATION[self.current_state]

        if elapsed >= min_dur:
            # Check for transition
            if self.rng.random() > 0.95:  # ~5% chance per check
                self._transition()
        
        # Update sub-state phase for smooth variations
        self._sub_state_phase = (now % 60.0) / 60.0
        return self.current_state

    def _transition(self):
        probs = self.TRANSITION_PROBS[self.current_state]
        states = list(probs.keys())
        weights = list(probs.values())
        new_state = self.rng.choice(states, p=weights)
        
        if new_state != self.current_state:
            logger.debug(
                f"[{self.machine_id}] State transition: "
                f"{self.current_state.value} → {new_state.value}"
            )
            self.current_state = new_state
            self._state_start_time = time.time()

    def force_state(self, state: SimulatedMachineState):
        """Force a specific state (for testing)."""
        self.current_state = state
        self._state_start_time = time.time()


class SignalGenerator:
    """
    Generates physically-plausible sensor signals for each machine state.
    Models real-world phenomena with appropriate noise and variability.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
        self._phase_accum = 0.0

    def generate_current(
        self, state: SimulatedMachineState, num_samples: int,
        sample_rate: int, phase: float = 0.0
    ) -> np.ndarray:
        """Generate current waveform based on machine state."""
        t = np.arange(num_samples) / sample_rate + phase
        freq = 50.0  # Mains frequency (Hz)
        
        if state == SimulatedMachineState.IDLE:
            # Standby current: small, mostly noise
            amplitude = 0.3 + self.rng.normal(0, 0.05)
            signal = amplitude * np.sin(2 * np.pi * freq * t)
            signal += 0.05 * np.sin(2 * np.pi * 3 * freq * t)  # 3rd harmonic
            noise = self.rng.normal(0, 0.02, num_samples)
            
        elif state == SimulatedMachineState.ACTIVE:
            # Full load current with harmonics and load variations
            base_amp = 8.0 + self.rng.normal(0, 0.5)
            # Simulate load variation (e.g., CNC cutting)
            load_mod = 1.0 + 0.3 * np.sin(2 * np.pi * 0.5 * t)
            amplitude = base_amp * load_mod
            
            signal = amplitude * np.sin(2 * np.pi * freq * t)
            # Add harmonics (typical for motor drives)
            signal += 0.15 * base_amp * np.sin(2 * np.pi * 3 * freq * t + 0.3)
            signal += 0.08 * base_amp * np.sin(2 * np.pi * 5 * freq * t + 0.5)
            signal += 0.04 * base_amp * np.sin(2 * np.pi * 7 * freq * t + 0.7)
            noise = self.rng.normal(0, 0.1, num_samples)
            
        elif state == SimulatedMachineState.FAULT:
            # Erratic current — asymmetry, spikes, intermittent
            base_amp = 6.0 + self.rng.normal(0, 1.5)
            signal = base_amp * np.sin(2 * np.pi * freq * t)
            
            # Phase imbalance
            signal += 2.0 * np.sin(2 * np.pi * freq * t + np.pi / 3)
            # Current spikes
            spike_positions = self.rng.choice(num_samples, size=max(1, num_samples // 200))
            for pos in spike_positions:
                width = min(20, num_samples - pos)
                signal[pos:pos + width] += self.rng.normal(5, 2)
            # High harmonic distortion
            signal += 0.3 * base_amp * np.sin(2 * np.pi * 3 * freq * t)
            signal += 0.2 * base_amp * np.sin(2 * np.pi * 5 * freq * t)
            noise = self.rng.normal(0, 0.3, num_samples)
            
        else:  # MAINTENANCE
            # Low, intermittent current (manual tool operation)
            amplitude = 1.5 + self.rng.normal(0, 0.3)
            on_off = (np.sin(2 * np.pi * 0.1 * t) > 0).astype(float)
            signal = amplitude * np.sin(2 * np.pi * freq * t) * on_off
            noise = self.rng.normal(0, 0.05, num_samples)
        
        return (signal + noise).astype(np.float32)

    def generate_vibration(
        self, state: SimulatedMachineState, num_samples: int,
        sample_rate: int, axis: str = "x"
    ) -> np.ndarray:
        """Generate vibration signal based on machine state."""
        t = np.arange(num_samples) / sample_rate
        
        # Axis-dependent characteristics
        axis_factor = {"x": 1.0, "y": 0.8, "z": 0.6}.get(axis, 1.0)
        
        if state == SimulatedMachineState.IDLE:
            # Low background vibration
            signal = 0.02 * axis_factor * self.rng.normal(0, 1, num_samples)
            # Building vibration at low frequency
            signal += 0.005 * np.sin(2 * np.pi * 12.5 * t)
            
        elif state == SimulatedMachineState.ACTIVE:
            # Spindle/motor frequency + harmonics
            motor_freq = 60.0  # Hz (3600 RPM)
            signal = 0.5 * axis_factor * np.sin(2 * np.pi * motor_freq * t)
            # Ball pass frequency (bearing signature)
            bpf = motor_freq * 4.2  # Typical ball pass frequency
            signal += 0.08 * np.sin(2 * np.pi * bpf * t)
            # Cutting forces (broadband)
            signal += 0.15 * axis_factor * self.rng.normal(0, 1, num_samples)
            # Structural resonance
            signal += 0.1 * np.sin(2 * np.pi * 250 * t)
            
        elif state == SimulatedMachineState.FAULT:
            # Bearing defect: strong impulses at defect frequency
            motor_freq = 58.0  # Slightly off nominal
            defect_freq = motor_freq * 3.56  # BPFO frequency
            
            # Impulse train at defect frequency
            impulse_period = sample_rate / defect_freq
            impulses = np.zeros(num_samples)
            positions = np.arange(0, num_samples, impulse_period).astype(int)
            for pos in positions:
                if pos < num_samples:
                    # Decaying impulse
                    remaining = min(50, num_samples - pos)
                    t_imp = np.arange(remaining) / sample_rate
                    impulses[pos:pos + remaining] += (
                        2.0 * axis_factor * np.exp(-50 * t_imp)
                        * np.sin(2 * np.pi * 800 * t_imp)
                    )
            
            signal = impulses
            signal += 0.3 * axis_factor * np.sin(2 * np.pi * motor_freq * t)
            signal += 0.4 * axis_factor * self.rng.normal(0, 1, num_samples)
            
        else:  # MAINTENANCE
            # Intermittent tapping, low-level vibration
            signal = 0.05 * axis_factor * self.rng.normal(0, 1, num_samples)
            # Random impact events
            num_impacts = self.rng.poisson(3)
            for _ in range(num_impacts):
                pos = self.rng.randint(0, max(1, num_samples - 100))
                remaining = min(100, num_samples - pos)
                t_imp = np.arange(remaining) / sample_rate
                signal[pos:pos + remaining] += (
                    0.8 * axis_factor * np.exp(-30 * t_imp)
                    * np.sin(2 * np.pi * 500 * t_imp)
                )
        
        return signal.astype(np.float32)

    def generate_acoustic(
        self, state: SimulatedMachineState, num_samples: int,
        sample_rate: int
    ) -> np.ndarray:
        """Generate acoustic signal based on machine state."""
        t = np.arange(num_samples) / sample_rate
        
        if state == SimulatedMachineState.IDLE:
            # Ambient noise — low level, broadband
            signal = 0.01 * self.rng.normal(0, 1, num_samples)
            # HVAC hum
            signal += 0.005 * np.sin(2 * np.pi * 120 * t)
            
        elif state == SimulatedMachineState.ACTIVE:
            # Machine operating noise — rich spectral content
            # Motor whine
            motor_freq = 3600 / 60 * 2  # Electrical frequency
            signal = 0.1 * np.sin(2 * np.pi * motor_freq * t)
            
            # Cutting/process noise — broadband high frequency
            signal += 0.3 * self._bandpass_noise(num_samples, sample_rate, 2000, 6000)
            
            # Coolant pump
            signal += 0.02 * np.sin(2 * np.pi * 350 * t)
            
            # General machine noise
            signal += 0.05 * self.rng.normal(0, 1, num_samples)
            
        elif state == SimulatedMachineState.FAULT:
            # Abnormal sounds — grinding, squealing
            signal = 0.15 * self.rng.normal(0, 1, num_samples)
            
            # Grinding noise (harsh broadband)
            signal += 0.4 * self._bandpass_noise(num_samples, sample_rate, 3000, 8000)
            
            # Squealing (tonal)
            squeal_freq = 4500 + self.rng.normal(0, 100)
            signal += 0.2 * np.sin(2 * np.pi * squeal_freq * t)
            
            # Intermittent clanking
            num_clanks = self.rng.poisson(5)
            for _ in range(num_clanks):
                pos = self.rng.randint(0, max(1, num_samples - 500))
                remaining = min(500, num_samples - pos)
                t_c = np.arange(remaining) / sample_rate
                signal[pos:pos + remaining] += (
                    0.5 * np.exp(-20 * t_c) * np.sin(2 * np.pi * 2000 * t_c)
                )
                
        else:  # MAINTENANCE
            # Hand tools, occasional speech
            signal = 0.03 * self.rng.normal(0, 1, num_samples)
            # Wrench sounds
            num_events = self.rng.poisson(2)
            for _ in range(num_events):
                pos = self.rng.randint(0, max(1, num_samples - 1000))
                remaining = min(1000, num_samples - pos)
                t_e = np.arange(remaining) / sample_rate
                signal[pos:pos + remaining] += (
                    0.15 * np.exp(-10 * t_e) * np.sin(2 * np.pi * 800 * t_e)
                )
        
        return signal.astype(np.float32)

    def _bandpass_noise(
        self, num_samples: int, sample_rate: int,
        low_freq: float, high_freq: float
    ) -> np.ndarray:
        """Generate bandpass-filtered noise."""
        noise = self.rng.normal(0, 1, num_samples)
        # Simple spectral shaping via FFT
        spectrum = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)
        mask = np.zeros_like(freqs)
        band = (freqs >= low_freq) & (freqs <= high_freq)
        mask[band] = 1.0
        # Smooth edges
        edge_width = max(1, int(len(freqs) * 0.01))
        for i in range(edge_width):
            factor = i / edge_width
            idx_lo = np.searchsorted(freqs, low_freq) - edge_width + i
            idx_hi = np.searchsorted(freqs, high_freq) + i
            if 0 <= idx_lo < len(mask):
                mask[idx_lo] = factor
            if 0 <= idx_hi < len(mask):
                mask[idx_hi] = 1.0 - factor
        
        shaped = np.fft.irfft(spectrum * mask, n=num_samples)
        return shaped.astype(np.float32)


class SimulatedSensor(BaseSensor):
    """
    Simulated sensor that generates realistic synthetic data.
    Used for development, testing, and demo without hardware.
    """

    def __init__(self, name: str, sensor_type: SensorType, config: dict,
                 state_manager: MachineStateManager,
                 signal_generator: SignalGenerator):
        super().__init__(name, sensor_type, config)
        self.state_manager = state_manager
        self.signal_gen = signal_generator
        self.sample_rate = config.get("sample_rate", 1000)
        self._axis = config.get("axis", "x")
        
    async def initialize(self) -> bool:
        self.status = SensorStatus.READY
        logger.info(f"[{self.name}] Simulated sensor initialized (type={self.sensor_type.value})")
        return True

    async def read_samples(self, num_samples: int) -> np.ndarray:
        """Generate synthetic samples based on current machine state."""
        state = self.state_manager.get_state()
        
        if self.sensor_type == SensorType.CURRENT:
            data = self.signal_gen.generate_current(
                state, num_samples, self.sample_rate
            )
        elif self.sensor_type == SensorType.VIBRATION:
            data = self.signal_gen.generate_vibration(
                state, num_samples, self.sample_rate, axis=self._axis
            )
        elif self.sensor_type == SensorType.ACOUSTIC:
            data = self.signal_gen.generate_acoustic(
                state, num_samples, self.sample_rate
            )
        else:
            data = self.signal_gen.generate_current(
                state, num_samples, self.sample_rate
            )
        
        # Simulate real-time delay
        duration = num_samples / self.sample_rate
        await asyncio.sleep(min(duration * 0.1, 0.05))
        
        return data

    async def shutdown(self) -> None:
        self.status = SensorStatus.UNINITIALIZED
        logger.info(f"[{self.name}] Simulated sensor shut down")
