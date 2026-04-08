"""
Base Sensor Interface
=====================
Abstract base class defining the contract for all sensor implementations.
Provides common lifecycle management, buffering, and error handling.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any
import time
import numpy as np
import logging
import asyncio

logger = logging.getLogger("nexus.acquisition")


class SensorType(Enum):
    CURRENT = "current"
    VIBRATION = "vibration"
    ACOUSTIC = "acoustic"
    VOLTAGE = "voltage"


class SensorStatus(Enum):
    UNINITIALIZED = "uninitialized"
    READY = "ready"
    ACQUIRING = "acquiring"
    ERROR = "error"
    CALIBRATING = "calibrating"


@dataclass
class SensorReading:
    """Container for a single sensor data window."""
    sensor_name: str
    sensor_type: SensorType
    timestamp: float
    samples: np.ndarray          # Raw sample array
    sample_rate: int             # Hz
    duration: float              # seconds
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def num_samples(self) -> int:
        return len(self.samples)
    
    def to_dict(self) -> dict:
        return {
            "sensor_name": self.sensor_name,
            "sensor_type": self.sensor_type.value,
            "timestamp": self.timestamp,
            "num_samples": self.num_samples,
            "sample_rate": self.sample_rate,
            "duration": self.duration,
            "rms": float(np.sqrt(np.mean(self.samples ** 2))),
            "peak": float(np.max(np.abs(self.samples))),
        }


class BaseSensor(ABC):
    """
    Abstract base for all sensor types.
    
    Lifecycle:
        initialize() → calibrate() → [read_samples() ...] → shutdown()
    """

    def __init__(self, name: str, sensor_type: SensorType, config: dict):
        self.name = name
        self.sensor_type = sensor_type
        self.config = config
        self.status = SensorStatus.UNINITIALIZED
        self.sample_rate: int = config.get("sample_rate", 1000)
        self._buffer: Optional[np.ndarray] = None
        self._buffer_pos: int = 0
        self._last_read_time: float = 0
        self._error_count: int = 0
        self._calibration_offset: float = 0.0
        self._calibration_scale: float = 1.0
        
    @abstractmethod
    async def initialize(self) -> bool:
        """Initialize hardware/software resources."""
        ...

    @abstractmethod
    async def read_samples(self, num_samples: int) -> np.ndarray:
        """Read raw samples from the sensor."""
        ...

    @abstractmethod
    async def shutdown(self) -> None:
        """Release hardware/software resources."""
        ...

    async def calibrate(self, duration: float = 5.0) -> dict:
        """
        Self-calibrate by collecting baseline data.
        Returns calibration parameters.
        """
        self.status = SensorStatus.CALIBRATING
        logger.info(f"[{self.name}] Calibrating for {duration}s...")
        
        num_samples = int(self.sample_rate * duration)
        baseline = await self.read_samples(num_samples)
        
        self._calibration_offset = float(np.mean(baseline))
        self._calibration_scale = float(np.std(baseline)) or 1.0
        
        self.status = SensorStatus.READY
        
        cal_info = {
            "sensor": self.name,
            "offset": self._calibration_offset,
            "scale": self._calibration_scale,
            "baseline_rms": float(np.sqrt(np.mean(baseline ** 2))),
            "baseline_peak": float(np.max(np.abs(baseline))),
            "num_samples": num_samples,
        }
        logger.info(f"[{self.name}] Calibration complete: offset={cal_info['offset']:.4f}, scale={cal_info['scale']:.4f}")
        return cal_info

    async def read_window(self, duration: float) -> SensorReading:
        """
        Read a time window of data from the sensor.
        
        Args:
            duration: Window duration in seconds
            
        Returns:
            SensorReading containing the raw samples
        """
        self.status = SensorStatus.ACQUIRING
        num_samples = int(self.sample_rate * duration)
        
        try:
            raw = await self.read_samples(num_samples)
            
            # Apply calibration
            calibrated = (raw - self._calibration_offset)
            
            self._last_read_time = time.time()
            self.status = SensorStatus.READY
            self._error_count = 0
            
            return SensorReading(
                sensor_name=self.name,
                sensor_type=self.sensor_type,
                timestamp=self._last_read_time,
                samples=calibrated,
                sample_rate=self.sample_rate,
                duration=duration,
            )
            
        except Exception as e:
            self._error_count += 1
            self.status = SensorStatus.ERROR
            logger.error(f"[{self.name}] Read error #{self._error_count}: {e}")
            
            if self._error_count > 10:
                logger.critical(f"[{self.name}] Too many errors, sensor may be disconnected")
            
            raise

    def get_status(self) -> dict:
        return {
            "name": self.name,
            "type": self.sensor_type.value,
            "status": self.status.value,
            "sample_rate": self.sample_rate,
            "last_read": self._last_read_time,
            "error_count": self._error_count,
            "calibration": {
                "offset": self._calibration_offset,
                "scale": self._calibration_scale,
            },
        }
