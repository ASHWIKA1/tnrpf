"""
Current Sensor — ADS1115 ADC via I2C
=====================================
Reads current clamp (CT) signals via a 16-bit ADS1115 ADC.
Supports two differential channels for dual current monitoring.

Hardware setup:
    CT clamp → burden resistor → ADS1115 differential input
    ADS1115 → Raspberry Pi I2C (SDA=GPIO2, SCL=GPIO3)
"""

import numpy as np
import logging
import asyncio
from typing import Optional

from src.acquisition.base_sensor import BaseSensor, SensorType, SensorStatus

logger = logging.getLogger("nexus.acquisition.current")

# Try to import hardware libraries (RPi only)
try:
    import board
    import busio
    import adafruit_ads1x15.ads1115 as ADS
    from adafruit_ads1x15.analog_in import AnalogIn
    HAS_ADS1115 = True
except ImportError:
    HAS_ADS1115 = False
    logger.debug("ADS1115 library not available — hardware mode disabled")


class CurrentSensor(BaseSensor):
    """
    Current sensor using ADS1115 16-bit ADC.
    
    Translates ADC voltage readings to current (Amps) using the
    CT ratio and burden resistor value.
    
    Config keys:
        adc_channel: 0-3 (differential pair)
        gain: ADS1115 PGA gain (2/3, 1, 2, 4, 8, 16)
        ct_ratio: Current transformer turns ratio
        burden_resistance: Burden resistor value (ohms)
    """

    # ADS1115 gain to voltage range mapping
    GAIN_MAP = {
        0.667: 6.144,
        1: 4.096,
        2: 2.048,
        4: 1.024,
        8: 0.512,
        16: 0.256,
    }

    def __init__(self, name: str, config: dict):
        super().__init__(name, SensorType.CURRENT, config)
        self.adc_channel = config.get("adc_channel", 0)
        self.gain = config.get("gain", 1)
        self.ct_ratio = config.get("ct_ratio", 100)
        self.burden_resistance = config.get("burden_resistance", 33.0)
        self._adc = None
        self._channel = None

    async def initialize(self) -> bool:
        if not HAS_ADS1115:
            logger.error(f"[{self.name}] ADS1115 library not available")
            self.status = SensorStatus.ERROR
            return False
        
        try:
            i2c = busio.I2C(board.SCL, board.SDA)
            self._adc = ADS.ADS1115(i2c)
            self._adc.gain = self.gain
            self._adc.data_rate = min(self.sample_rate, 860)  # ADS1115 max
            
            # Set up differential channel
            if self.adc_channel == 0:
                self._channel = AnalogIn(self._adc, ADS.P0, ADS.P1)
            elif self.adc_channel == 1:
                self._channel = AnalogIn(self._adc, ADS.P2, ADS.P3)
            else:
                self._channel = AnalogIn(self._adc, ADS.P0)
            
            self.status = SensorStatus.READY
            logger.info(f"[{self.name}] ADS1115 initialized (ch={self.adc_channel}, gain={self.gain})")
            return True
            
        except Exception as e:
            logger.error(f"[{self.name}] Failed to initialize ADS1115: {e}")
            self.status = SensorStatus.ERROR
            return False

    async def read_samples(self, num_samples: int) -> np.ndarray:
        """
        Read current samples from ADC.
        
        Note: ADS1115 max rate is 860 SPS. For higher effective rates,
        we interpolate between samples.
        """
        if self._channel is None:
            raise RuntimeError(f"[{self.name}] Sensor not initialized")
        
        samples = np.zeros(num_samples, dtype=np.float32)
        adc_rate = min(self.sample_rate, 860)
        adc_samples = min(num_samples, int(num_samples * adc_rate / self.sample_rate))
        
        raw = np.zeros(adc_samples, dtype=np.float32)
        interval = 1.0 / adc_rate
        
        for i in range(adc_samples):
            voltage = self._channel.voltage
            # Convert voltage to current: I = V / R_burden * CT_ratio
            raw[i] = (voltage / self.burden_resistance) * self.ct_ratio
            if i < adc_samples - 1:
                await asyncio.sleep(interval * 0.8)  # Slight margin
        
        # Interpolate if needed
        if adc_samples < num_samples:
            x_old = np.linspace(0, 1, adc_samples)
            x_new = np.linspace(0, 1, num_samples)
            samples = np.interp(x_new, x_old, raw)
        else:
            samples = raw[:num_samples]
        
        return samples

    async def shutdown(self) -> None:
        self._channel = None
        self._adc = None
        self.status = SensorStatus.UNINITIALIZED
        logger.info(f"[{self.name}] Current sensor shut down")
