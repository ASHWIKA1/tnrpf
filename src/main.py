#!/usr/bin/env python3
"""
NEXUS Edge Intelligence Platform — Main Entry Point
====================================================
Orchestrates all subsystems: acquisition, processing, inference,
storage, messaging, and the API dashboard server.
"""

import asyncio
import logging
import signal
import sys
import os
import time
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.logging import RichHandler

# ---------------------------------------------------------------------------
# Logging bootstrap
# ---------------------------------------------------------------------------
console = Console()

def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )

logger = logging.getLogger("nexus")

# ---------------------------------------------------------------------------
# Configuration loader
# ---------------------------------------------------------------------------
def load_config(config_path: str = "config/default.yaml") -> dict:
    """Load and validate the YAML configuration."""
    path = Path(config_path)
    if not path.exists():
        # Fall back to config relative to project root
        project_root = Path(__file__).parent.parent
        path = project_root / config_path
    
    if not path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)
    
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Configuration loaded from {path}")
    return config

# ---------------------------------------------------------------------------
# Subsystem imports (deferred to allow config-based initialization)
# ---------------------------------------------------------------------------

class NexusPlatform:
    """
    Main platform orchestrator. Manages lifecycle of all subsystems.
    """

    def __init__(self, config: dict):
        self.config = config
        self.running = False
        self._tasks: list[asyncio.Task] = []
        
        # Subsystem references (initialized in start())
        self.sensor_manager = None
        self.signal_processor = None
        self.inference_engine = None
        self.storage = None
        self.mqtt_bus = None
        self.api_server = None
        
    async def start(self):
        """Initialize and start all subsystems."""
        self.running = True
        banner = """
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║     ███╗   ██╗███████╗██╗  ██╗██╗   ██╗███████╗              ║
║     ████╗  ██║██╔════╝╚██╗██╔╝██║   ██║██╔════╝              ║
║     ██╔██╗ ██║█████╗   ╚███╔╝ ██║   ██║███████╗              ║
║     ██║╚██╗██║██╔══╝   ██╔██╗ ██║   ██║╚════██║              ║
║     ██║ ╚████║███████╗██╔╝ ██╗╚██████╔╝███████║              ║
║     ╚═╝  ╚═══╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝              ║
║                                                               ║
║     Non-Intrusive Edge Intelligence for Smart Manufacturing   ║
║     Version 1.0.0                                             ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
"""
        console.print(banner, style="bold cyan")
        
        # Ensure data directories exist
        data_dir = Path(self.config["system"]["data_dir"])
        data_dir.mkdir(parents=True, exist_ok=True)
        models_dir = Path(self.config["system"]["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Initialize Storage
            logger.info("📦 Initializing time-series storage...")
            from src.storage.timeseries_db import TimeSeriesDB
            self.storage = TimeSeriesDB(self.config["storage"])
            await self.storage.initialize()

            # 2. Initialize MQTT Bus
            logger.info("📡 Initializing MQTT message bus...")
            from src.messaging.mqtt_bus import MQTTBus
            self.mqtt_bus = MQTTBus(self.config["mqtt"])
            await self.mqtt_bus.connect()

            # 3. Initialize Sensor Manager
            logger.info("🔌 Initializing sensor acquisition...")
            from src.acquisition.sensor_manager import SensorManager
            self.sensor_manager = SensorManager(self.config["acquisition"])
            await self.sensor_manager.initialize()

            # 4. Initialize Signal Processor
            logger.info("📊 Initializing signal processing pipeline...")
            from src.processing.signal_processor import SignalProcessor
            self.signal_processor = SignalProcessor(self.config["processing"])

            # 5. Initialize Inference Engine
            logger.info("🧠 Initializing AI inference engine...")
            from src.inference.engine import InferenceEngine
            self.inference_engine = InferenceEngine(
                self.config["models"],
                self.config["inference"],
                self.config.get("calibration", {}),
            )
            await self.inference_engine.initialize()

            # 6. Start API Server (non-blocking)
            logger.info("🌐 Starting API & Dashboard server...")
            from src.api.server import create_app, start_server
            app = create_app(self)
            self._tasks.append(
                asyncio.create_task(start_server(app, self.config["api"]))
            )
            
            # 7. Start the main processing loop
            logger.info("🚀 Starting main processing loop...")
            self._tasks.append(
                asyncio.create_task(self._processing_loop())
            )

            # 8. Start data retention cleanup
            logger.info("🗑️  Starting data retention manager...")
            from src.storage.data_retention import DataRetentionManager
            retention = DataRetentionManager(self.storage, self.config["storage"])
            self._tasks.append(
                asyncio.create_task(retention.run())
            )

            # Print startup summary
            self._print_status()
            
            port = self.config["api"]["port"]
            logger.info(f"✅ NEXUS is ready! Dashboard: http://localhost:{port}")
            
            # Wait for all tasks
            await asyncio.gather(*self._tasks)
            
        except asyncio.CancelledError:
            logger.info("Platform shutdown requested.")
        except Exception as e:
            logger.exception(f"Fatal error during startup: {e}")
            raise
        finally:
            await self.stop()

    async def _processing_loop(self):
        """
        Main loop: acquire → process → infer → store → publish.
        Runs continuously with configurable interval.
        """
        interval = self.config["inference"]["batch_interval"]
        machines = self.config.get("machines", [])
        
        logger.info(
            f"Processing loop started — {len(machines)} machine(s), "
            f"interval={interval}s"
        )
        
        cycle_count = 0
        while self.running:
            cycle_start = time.monotonic()
            cycle_count += 1
            
            try:
                for machine in machines:
                    machine_id = machine["id"]
                    
                    # --- ACQUIRE ---
                    raw_data = await self.sensor_manager.read_window(
                        machine_id=machine_id,
                        duration=self.config["processing"]["window_size"],
                    )
                    if raw_data is None:
                        continue
                    
                    # --- PROCESS ---
                    features = self.signal_processor.extract_features(raw_data)
                    
                    # --- INFER ---
                    result = await self.inference_engine.predict(
                        machine_id=machine_id,
                        features=features,
                    )
                    
                    # --- STORE ---
                    await self.storage.write_telemetry(
                        machine_id=machine_id,
                        features=features,
                        state=result["state"],
                        confidence=result["confidence"],
                        anomaly_score=result["anomaly_score"],
                    )
                    
                    # --- PUBLISH ---
                    await self.mqtt_bus.publish_state(machine_id, result)
                    
                    # Check for alerts
                    if result.get("alert"):
                        await self.mqtt_bus.publish_alert(
                            machine_id, result["alert"]
                        )
                        await self.storage.write_alert(
                            machine_id, result["alert"]
                        )
                        
            except Exception as e:
                logger.error(f"Processing cycle {cycle_count} error: {e}")
            
            # Maintain timing
            elapsed = time.monotonic() - cycle_start
            sleep_time = max(0, interval - elapsed)
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
            elif elapsed > interval * 2:
                logger.warning(
                    f"Processing cycle took {elapsed:.1f}s "
                    f"(target: {interval}s) — consider reducing machines"
                )

    async def stop(self):
        """Gracefully shut down all subsystems."""
        logger.info("🛑 Shutting down NEXUS platform...")
        self.running = False
        
        for task in self._tasks:
            task.cancel()
        
        if self.sensor_manager:
            await self.sensor_manager.shutdown()
        if self.mqtt_bus:
            await self.mqtt_bus.disconnect()
        if self.storage:
            await self.storage.close()
        
        logger.info("👋 NEXUS shutdown complete.")

    def _print_status(self):
        table = Table(title="NEXUS Subsystem Status", show_lines=True)
        table.add_column("Subsystem", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Details")
        
        mode = self.config["acquisition"]["mode"]
        table.add_row("Acquisition", "✅ Online", f"Mode: {mode}")
        table.add_row("Processing", "✅ Online",
                       f"Window: {self.config['processing']['window_size']}s")
        table.add_row("Inference", "✅ Online",
                       f"Workers: {self.config['inference']['num_workers']}")
        table.add_row("Storage", "✅ Online",
                       f"Retention: {self.config['storage']['retention_days']}d")
        table.add_row("MQTT Bus", "✅ Online",
                       f"Port: {self.config['mqtt']['broker_port']}")
        table.add_row("API/Dashboard", "✅ Online",
                       f"Port: {self.config['api']['port']}")
        
        console.print(table)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

@click.group()
def cli():
    """NEXUS Edge Intelligence Platform"""
    pass


@cli.command()
@click.option("--config", "-c", default="config/default.yaml",
              help="Path to configuration file")
@click.option("--log-level", "-l", default="INFO",
              help="Logging level (DEBUG, INFO, WARNING, ERROR)")
def run(config: str, log_level: str):
    """Start the NEXUS platform."""
    setup_logging(log_level)
    cfg = load_config(config)
    platform = NexusPlatform(cfg)
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    # Handle graceful shutdown
    def _signal_handler():
        logger.info("Received shutdown signal")
        loop.create_task(platform.stop())
    
    try:
        if sys.platform != "win32":
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, _signal_handler)
        
        loop.run_until_complete(platform.start())
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
        loop.run_until_complete(platform.stop())
    finally:
        loop.close()


@cli.command()
@click.option("--config", "-c", default="config/default.yaml")
def check(config: str):
    """Validate configuration and system readiness."""
    setup_logging("INFO")
    cfg = load_config(config)
    
    console.print(Panel("NEXUS System Check", style="bold cyan"))
    
    # Check Python version
    py_ver = sys.version_info
    ok = py_ver >= (3, 10)
    status = "✅" if ok else "❌"
    console.print(f"  {status} Python {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    
    # Check dependencies
    deps = ["numpy", "scipy", "yaml", "fastapi", "paho.mqtt"]
    for dep in deps:
        try:
            __import__(dep)
            console.print(f"  ✅ {dep}")
        except ImportError:
            console.print(f"  ❌ {dep} — not installed")
    
    # Check data directory
    data_dir = Path(cfg["system"]["data_dir"])
    console.print(f"  {'✅' if data_dir.exists() else '⚠️'} Data dir: {data_dir}")
    
    # Check model files
    for model_name in ["state_classifier", "anomaly_detector"]:
        model_path = Path(cfg["models"][model_name]["path"])
        exists = model_path.exists()
        console.print(
            f"  {'✅' if exists else '⚠️'} {model_name}: {model_path} "
            f"{'(found)' if exists else '(will be created on first run)'}"
        )
    
    console.print("\n[bold green]System check complete.[/bold green]")


@cli.command()
@click.option("--config", "-c", default="config/default.yaml")
@click.option("--duration", "-d", default=300, help="Training data duration in seconds")
@click.option("--output", "-o", default="models/", help="Output directory for models")
def train(config: str, duration: int, output: str):
    """Train ML models using synthetic or recorded data."""
    setup_logging("INFO")
    cfg = load_config(config)
    
    console.print(Panel("NEXUS Model Training", style="bold cyan"))
    
    from scripts.train_models import ModelTrainer
    trainer = ModelTrainer(cfg, output_dir=output)
    trainer.train_all(duration=duration)


if __name__ == "__main__":
    cli()
