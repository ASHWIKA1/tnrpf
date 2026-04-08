"""
FastAPI Server
==============
REST API + WebSocket server for the NEXUS dashboard.
Serves the static dashboard files and provides real-time data endpoints.
"""

import asyncio
import json
import time
import logging
from pathlib import Path
from typing import Optional, Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("nexus.api")


class ConnectionManager:
    """Manages WebSocket connections for real-time updates."""
    
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(f"WebSocket client connected ({len(self.active_connections)} total)")
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)
        logger.info(f"WebSocket client disconnected ({len(self.active_connections)} total)")
    
    async def broadcast(self, message: dict):
        dead = set()
        for conn in self.active_connections:
            try:
                await conn.send_json(message)
            except Exception:
                dead.add(conn)
        self.active_connections -= dead


ws_manager = ConnectionManager()


def create_app(platform) -> FastAPI:
    """Create the FastAPI application with all routes."""
    
    app = FastAPI(
        title="NEXUS Edge Intelligence API",
        description="AI-Driven Non-Intrusive Edge Intelligence Platform",
        version="1.0.0",
    )
    
    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Store platform reference
    app.state.platform = platform
    
    # === Dashboard Static Files ===
    dashboard_dir = Path(__file__).parent.parent / "dashboard"
    if dashboard_dir.exists():
        app.mount("/static", StaticFiles(directory=str(dashboard_dir)), name="static")
    
    @app.get("/")
    async def serve_dashboard():
        index = dashboard_dir / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return JSONResponse({"message": "NEXUS API is running. Dashboard not found."})
    
    # === System Endpoints ===
    @app.get("/api/system/status")
    async def system_status():
        p = platform
        return {
            "status": "running" if p.running else "stopped",
            "uptime": time.time() - getattr(p, '_start_time', time.time()),
            "version": "1.0.0",
            "mode": p.config.get("acquisition", {}).get("mode", "unknown"),
            "machines": len(p.config.get("machines", [])),
        }
    
    @app.get("/api/system/health")
    async def system_health():
        import psutil
        proc = psutil.Process()
        return {
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "memory_mb": round(proc.memory_info().rss / 1024 / 1024, 1),
            "memory_percent": proc.memory_percent(),
            "disk_usage": psutil.disk_usage('/').percent if hasattr(psutil, 'disk_usage') else 0,
        }
    
    # === Machine Endpoints ===
    @app.get("/api/machines")
    async def list_machines():
        machines = platform.config.get("machines", [])
        result = []
        for m in machines:
            mid = m["id"]
            state_data = platform.mqtt_bus.get_latest(
                f"nexus/state/{mid}"
            ) if platform.mqtt_bus else None
            
            result.append({
                **m,
                "current_state": state_data.get("state", "unknown") if state_data else "unknown",
                "confidence": state_data.get("confidence", 0) if state_data else 0,
                "anomaly_score": state_data.get("anomaly_score", 0) if state_data else 0,
                "last_update": state_data.get("timestamp") if state_data else None,
            })
        return result
    
    @app.get("/api/machines/{machine_id}")
    async def get_machine(machine_id: str):
        machines = platform.config.get("machines", [])
        machine = next((m for m in machines if m["id"] == machine_id), None)
        if not machine:
            return JSONResponse({"error": "Machine not found"}, status_code=404)
        
        state_data = platform.mqtt_bus.get_latest(
            f"nexus/state/{machine_id}"
        ) if platform.mqtt_bus else {}
        
        utilization = {}
        if platform.storage:
            utilization = await platform.storage.get_machine_utilization(machine_id)
        
        return {
            **machine,
            "state": state_data or {},
            "utilization": utilization,
        }
    
    # === Telemetry Endpoints ===
    @app.get("/api/telemetry/{machine_id}")
    async def get_telemetry(machine_id: str, hours: int = 1, limit: int = 500):
        if not platform.storage:
            return []
        start = time.time() - (hours * 3600)
        return await platform.storage.get_telemetry(machine_id, start, limit=limit)
    
    @app.get("/api/utilization/{machine_id}")
    async def get_utilization(machine_id: str, hours: int = 24):
        if not platform.storage:
            return {}
        return await platform.storage.get_machine_utilization(machine_id, hours)
    
    # === Alert Endpoints ===
    @app.get("/api/alerts")
    async def get_alerts(machine_id: Optional[str] = None, limit: int = 50):
        if not platform.storage:
            return []
        return await platform.storage.get_alerts(machine_id, limit)
    
    @app.post("/api/alerts/{alert_id}/acknowledge")
    async def acknowledge_alert(alert_id: int):
        if platform.storage and platform.storage._db:
            await platform.storage._db.execute(
                "UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,)
            )
            await platform.storage._db.commit()
        return {"status": "acknowledged"}
    
    # === Inference Stats ===
    @app.get("/api/inference/stats")
    async def inference_stats():
        if platform.inference_engine:
            return platform.inference_engine.get_stats()
        return {}
    
    # === Storage Stats ===
    @app.get("/api/storage/stats")
    async def storage_stats():
        if platform.storage:
            return await platform.storage.get_db_stats()
        return {}
    
    # === WebSocket for Real-Time Updates ===
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await ws_manager.connect(websocket)
        
        # Start a task to push updates
        push_task = asyncio.create_task(
            _push_updates(websocket, platform)
        )
        
        try:
            while True:
                data = await websocket.receive_text()
                # Handle incoming commands if needed
                try:
                    cmd = json.loads(data)
                    logger.debug(f"WS command: {cmd}")
                except json.JSONDecodeError:
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            push_task.cancel()
            ws_manager.disconnect(websocket)
    
    return app


async def _push_updates(websocket: WebSocket, platform):
    """Push real-time updates to a WebSocket client."""
    while True:
        try:
            machines = platform.config.get("machines", [])
            update = {
                "type": "state_update",
                "timestamp": time.time(),
                "machines": {},
            }
            
            for m in machines:
                mid = m["id"]
                state_data = None
                if platform.mqtt_bus:
                    state_data = platform.mqtt_bus.get_latest(f"nexus/state/{mid}")
                
                update["machines"][mid] = {
                    "name": m.get("name", mid),
                    "type": m.get("type", "unknown"),
                    "state": state_data.get("state", "unknown") if state_data else "unknown",
                    "confidence": state_data.get("confidence", 0) if state_data else 0,
                    "anomaly_score": state_data.get("anomaly_score", 0) if state_data else 0,
                    "probabilities": state_data.get("probabilities", {}) if state_data else {},
                }
            
            # Add system health
            try:
                import psutil
                update["system"] = {
                    "cpu_percent": psutil.cpu_percent(interval=0),
                    "memory_mb": round(psutil.Process().memory_info().rss / 1024 / 1024, 1),
                }
            except Exception:
                update["system"] = {}
            
            await websocket.send_json(update)
            await asyncio.sleep(1)
            
        except Exception:
            break


async def start_server(app: FastAPI, config: dict):
    """Start the uvicorn server as an async task."""
    server_config = uvicorn.Config(
        app,
        host=config.get("host", "0.0.0.0"),
        port=config.get("port", 8420),
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(server_config)
    await server.serve()
