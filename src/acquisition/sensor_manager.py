"""
Sensor Manager
==============
Orchestrates multiple sensors across multiple machines.
Handles initialization, mode selection (hardware vs simulator),
and coordinated data acquisition.
"""

import asyncio
import logging
import time
import numpy as np
from typing import Dict, List, Optional, Any

from src.acquisition.base_sensor import BaseSensor, SensorType, SensorReading
from src.acquisition.simulator import (
    SimulatedSensor, MachineStateManager, SignalGenerator
)

logger = logging.getLogger("nexus.acquisition")


class SensorManager:
    """
    Manages all sensors for all machines. Provides unified interface
    for acquiring synchronized multi-modal data windows.
    """

    def __init__(self, config: dict):
        self.config = config
        self.mode = config.get("mode", "simulator")
        self.sensors: Dict[str, BaseSensor] = {}
        self._machine_sensors: Dict[str, List[str]] = {}
        self._state_managers: Dict[str, MachineStateManager] = {}
        self._signal_generators: Dict[str, SignalGenerator] = {}
        self._sample_rates = config.get("sampling_rates", {})

    async def initialize(self):
        """Initialize all sensors based on configuration."""
        if self.mode == "simulator":
            await self._init_simulator()
        else:
            await self._init_hardware()
        
        logger.info(
            f"SensorManager initialized: mode={self.mode}, "
            f"sensors={len(self.sensors)}"
        )

    async def _init_simulator(self):
        """Create simulated sensors for all configured channels."""
        channels = self.config.get("channels", {})
        
        for sensor_type_name, channel_list in channels.items():
            sensor_type = SensorType(sensor_type_name)
            base_rate = self._sample_rates.get(sensor_type_name, 1000)
            
            for ch_config in channel_list:
                name = ch_config["name"]
                ch_config["sample_rate"] = base_rate
                
                # Create state manager per implicit machine
                machine_id = self._infer_machine(name)
                if machine_id not in self._state_managers:
                    seed = hash(machine_id) % (2**31)
                    self._state_managers[machine_id] = MachineStateManager(
                        machine_id, seed=seed
                    )
                    self._signal_generators[machine_id] = SignalGenerator(
                        seed=seed + 1
                    )
                
                sensor = SimulatedSensor(
                    name=name,
                    sensor_type=sensor_type,
                    config=ch_config,
                    state_manager=self._state_managers[machine_id],
                    signal_generator=self._signal_generators[machine_id],
                )
                await sensor.initialize()
                self.sensors[name] = sensor

    async def _init_hardware(self):
        """Initialize real hardware sensors."""
        channels = self.config.get("channels", {})
        
        for sensor_type_name, channel_list in channels.items():
            base_rate = self._sample_rates.get(sensor_type_name, 1000)
            
            for ch_config in channel_list:
                name = ch_config["name"]
                ch_config["sample_rate"] = base_rate
                sensor = None
                
                if sensor_type_name == "current":
                    from src.acquisition.current_sensor import CurrentSensor
                    sensor = CurrentSensor(name, ch_config)
                elif sensor_type_name == "vibration":
                    from src.acquisition.vibration_sensor import VibrationSensor
                    sensor = VibrationSensor(name, ch_config)
                elif sensor_type_name == "acoustic":
                    from src.acquisition.acoustic_sensor import AcousticSensor
                    sensor = AcousticSensor(name, ch_config)
                
                if sensor:
                    success = await sensor.initialize()
                    if success:
                        self.sensors[name] = sensor
                    else:
                        logger.warning(f"[{name}] Hardware init failed, creating simulator fallback")
                        machine_id = self._infer_machine(name)
                        if machine_id not in self._state_managers:
                            self._state_managers[machine_id] = MachineStateManager(machine_id)
                            self._signal_generators[machine_id] = SignalGenerator()
                        
                        fallback = SimulatedSensor(
                            name, SensorType(sensor_type_name), ch_config,
                            self._state_managers[machine_id],
                            self._signal_generators[machine_id],
                        )
                        await fallback.initialize()
                        self.sensors[name] = fallback

    def register_machine_sensors(self, machines: list):
        """Map machines to their assigned sensors."""
        for machine in machines:
            mid = machine["id"]
            self._machine_sensors[mid] = machine.get("sensors", [])
            if mid not in self._state_managers:
                seed = hash(mid) % (2**31)
                self._state_managers[mid] = MachineStateManager(mid, seed=seed)
                self._signal_generators[mid] = SignalGenerator(seed=seed + 1)

    async def read_window(
        self, machine_id: str, duration: float
    ) -> Optional[Dict[str, SensorReading]]:
        """
        Read a synchronized data window from all sensors for a machine.
        Returns dict mapping sensor_name → SensorReading.
        """
        sensor_names = self._machine_sensors.get(machine_id)
        
        if sensor_names is None:
            # If no mapping, use all sensors
            sensor_names = list(self.sensors.keys())
        
        readings: Dict[str, SensorReading] = {}
        tasks = []
        names = []
        
        for name in sensor_names:
            sensor = self.sensors.get(name)
            if sensor is None:
                continue
            tasks.append(sensor.read_window(duration))
            names.append(name)
        
        if not tasks:
            return None
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for name, result in zip(names, results):
            if isinstance(result, Exception):
                logger.error(f"[{name}] Read failed: {result}")
            else:
                readings[name] = result
        
        return readings if readings else None

    def get_machine_state(self, machine_id: str) -> Optional[str]:
        """Get simulated machine state (simulator mode only)."""
        mgr = self._state_managers.get(machine_id)
        if mgr:
            return mgr.get_state().value
        return None

    def get_status(self) -> dict:
        return {
            "mode": self.mode,
            "total_sensors": len(self.sensors),
            "sensors": {
                name: sensor.get_status()
                for name, sensor in self.sensors.items()
            },
        }

    async def shutdown(self):
        for name, sensor in self.sensors.items():
            try:
                await sensor.shutdown()
            except Exception as e:
                logger.error(f"[{name}] Shutdown error: {e}")
        self.sensors.clear()
        logger.info("SensorManager shut down")

    @staticmethod
    def _infer_machine(sensor_name: str) -> str:
        return "machine_001"
