"""
Acoustic Sensor — I2S MEMS Microphone (INMP441 / SPH0645)
==========================================================
Reads audio data from I2S MEMS microphones for acoustic emission monitoring.
"""

import numpy as np
import logging
import asyncio
from src.acquisition.base_sensor import BaseSensor, SensorType, SensorStatus

logger = logging.getLogger("nexus.acquisition.acoustic")

try:
    import sounddevice as sd
    HAS_AUDIO = True
except ImportError:
    HAS_AUDIO = False


class AcousticSensor(BaseSensor):
    """I2S microphone sensor for acoustic emission monitoring."""

    def __init__(self, name: str, config: dict):
        super().__init__(name, SensorType.ACOUSTIC, config)
        self.sample_rate = config.get("sample_rate", 16000)
        self.gain_db = config.get("gain", 24)
        self._device_index = config.get("device_index", None)
        self._gain_linear = 10 ** (self.gain_db / 20.0)

    async def initialize(self) -> bool:
        if not HAS_AUDIO:
            logger.error(f"[{self.name}] sounddevice library not available")
            self.status = SensorStatus.ERROR
            return False
        try:
            devices = sd.query_devices()
            if self._device_index is None:
                for i, d in enumerate(devices):
                    if d["max_input_channels"] > 0:
                        self._device_index = i
                        break
            self.status = SensorStatus.READY
            logger.info(f"[{self.name}] Audio initialized (device={self._device_index})")
            return True
        except Exception as e:
            logger.error(f"[{self.name}] Init failed: {e}")
            self.status = SensorStatus.ERROR
            return False

    async def read_samples(self, num_samples: int) -> np.ndarray:
        duration = num_samples / self.sample_rate
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(
            None,
            lambda: sd.rec(
                num_samples, samplerate=self.sample_rate,
                channels=1, dtype="float32",
                device=self._device_index, blocking=True
            ),
        )
        return (data.flatten() * self._gain_linear).astype(np.float32)

    async def shutdown(self) -> None:
        self.status = SensorStatus.UNINITIALIZED
        logger.info(f"[{self.name}] Acoustic sensor shut down")
