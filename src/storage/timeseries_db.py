"""
Time-Series Database
====================
SQLite-based time-series storage optimized for sensor telemetry.
Uses WAL mode for concurrent read/write and batch inserts for performance.
"""

import asyncio
import aiosqlite
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import deque

logger = logging.getLogger("nexus.storage")


class TimeSeriesDB:
    """
    Async SQLite time-series database for telemetry storage.
    
    Tables:
        telemetry — Machine metrics at each inference cycle
        alerts — Generated alerts and notifications
        machine_summary — Aggregated utilization statistics
    """

    def __init__(self, config: dict):
        self.db_path = config.get("database_path", "./data/nexus_telemetry.db")
        self.write_interval = config.get("write_interval", 5)
        self.max_batch_size = config.get("max_batch_size", 1000)
        self._db: Optional[aiosqlite.Connection] = None
        self._write_buffer: deque = deque(maxlen=5000)
        self._alert_buffer: deque = deque(maxlen=500)
        self._last_write = time.time()

    async def initialize(self):
        """Create database and tables."""
        db_dir = Path(self.db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)
        
        self._db = await aiosqlite.connect(self.db_path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.execute("PRAGMA cache_size=10000")
        
        await self._db.executescript("""
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                machine_id TEXT NOT NULL,
                state TEXT NOT NULL,
                confidence REAL,
                anomaly_score REAL,
                features_json TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_telemetry_ts 
                ON telemetry(timestamp);
            CREATE INDEX IF NOT EXISTS idx_telemetry_machine 
                ON telemetry(machine_id, timestamp);
            
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                machine_id TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT,
                details_json TEXT,
                acknowledged INTEGER DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_alerts_machine 
                ON alerts(machine_id, timestamp);
            
            CREATE TABLE IF NOT EXISTS machine_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                machine_id TEXT NOT NULL,
                total_seconds REAL DEFAULT 0,
                idle_seconds REAL DEFAULT 0,
                active_seconds REAL DEFAULT 0,
                fault_seconds REAL DEFAULT 0,
                maintenance_seconds REAL DEFAULT 0,
                anomaly_count INTEGER DEFAULT 0,
                alert_count INTEGER DEFAULT 0,
                avg_anomaly_score REAL DEFAULT 0,
                UNIQUE(date, machine_id)
            );
        """)
        
        await self._db.commit()
        logger.info(f"TimeSeriesDB initialized at {self.db_path}")

    async def write_telemetry(
        self, machine_id: str, features: Any,
        state: str, confidence: float, anomaly_score: float
    ):
        """Buffer a telemetry record for batch writing."""
        record = (
            time.time(), machine_id, state, confidence, anomaly_score,
            json.dumps(features.tolist() if hasattr(features, 'tolist') else [])
        )
        self._write_buffer.append(record)
        
        # Flush if buffer is full or interval elapsed
        now = time.time()
        if (len(self._write_buffer) >= self.max_batch_size or
                now - self._last_write >= self.write_interval):
            await self._flush_telemetry()

    async def _flush_telemetry(self):
        """Batch write buffered telemetry records."""
        if not self._write_buffer or not self._db:
            return
        
        records = list(self._write_buffer)
        self._write_buffer.clear()
        self._last_write = time.time()
        
        try:
            await self._db.executemany(
                "INSERT INTO telemetry (timestamp, machine_id, state, confidence, anomaly_score, features_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                records
            )
            await self._db.commit()
        except Exception as e:
            logger.error(f"Failed to flush telemetry: {e}")

    async def write_alert(self, machine_id: str, alert: dict):
        """Write an alert record."""
        if not self._db:
            return
        try:
            await self._db.execute(
                "INSERT INTO alerts (timestamp, machine_id, alert_type, severity, message, details_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    alert.get("timestamp", time.time()),
                    machine_id,
                    alert.get("type", "unknown"),
                    alert.get("severity", "info"),
                    alert.get("message", ""),
                    json.dumps(alert.get("details", {})),
                )
            )
            await self._db.commit()
        except Exception as e:
            logger.error(f"Failed to write alert: {e}")

    async def get_telemetry(
        self, machine_id: str, start_time: float,
        end_time: Optional[float] = None, limit: int = 1000
    ) -> List[dict]:
        """Query telemetry data for a machine."""
        if not self._db:
            return []
        
        end_time = end_time or time.time()
        cursor = await self._db.execute(
            "SELECT timestamp, state, confidence, anomaly_score "
            "FROM telemetry WHERE machine_id=? AND timestamp BETWEEN ? AND ? "
            "ORDER BY timestamp DESC LIMIT ?",
            (machine_id, start_time, end_time, limit)
        )
        rows = await cursor.fetchall()
        return [
            {"timestamp": r[0], "state": r[1], "confidence": r[2], "anomaly_score": r[3]}
            for r in rows
        ]

    async def get_alerts(
        self, machine_id: Optional[str] = None,
        limit: int = 50, unacknowledged_only: bool = False
    ) -> List[dict]:
        """Query alerts."""
        if not self._db:
            return []
        
        query = "SELECT id, timestamp, machine_id, alert_type, severity, message, acknowledged FROM alerts"
        params = []
        conditions = []
        
        if machine_id:
            conditions.append("machine_id=?")
            params.append(machine_id)
        if unacknowledged_only:
            conditions.append("acknowledged=0")
        
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor = await self._db.execute(query, params)
        rows = await cursor.fetchall()
        return [
            {
                "id": r[0], "timestamp": r[1], "machine_id": r[2],
                "type": r[3], "severity": r[4], "message": r[5],
                "acknowledged": bool(r[6])
            }
            for r in rows
        ]

    async def get_machine_utilization(
        self, machine_id: str, hours: int = 24
    ) -> dict:
        """Calculate machine utilization over a time period."""
        if not self._db:
            return {}
        
        start = time.time() - (hours * 3600)
        cursor = await self._db.execute(
            "SELECT state, COUNT(*) as cnt FROM telemetry "
            "WHERE machine_id=? AND timestamp > ? GROUP BY state",
            (machine_id, start)
        )
        rows = await cursor.fetchall()
        
        total = sum(r[1] for r in rows) or 1
        utilization = {}
        for state, cnt in rows:
            utilization[state] = round(cnt / total * 100, 1)
        
        return {
            "machine_id": machine_id,
            "period_hours": hours,
            "total_samples": total,
            "utilization": utilization,
            "oee_estimate": utilization.get("active", 0),
        }

    async def get_db_stats(self) -> dict:
        """Get database statistics."""
        if not self._db:
            return {}
        
        cursor = await self._db.execute("SELECT COUNT(*) FROM telemetry")
        telemetry_count = (await cursor.fetchone())[0]
        
        cursor = await self._db.execute("SELECT COUNT(*) FROM alerts")
        alert_count = (await cursor.fetchone())[0]
        
        db_size = Path(self.db_path).stat().st_size if Path(self.db_path).exists() else 0
        
        return {
            "telemetry_records": telemetry_count,
            "alert_records": alert_count,
            "database_size_mb": round(db_size / (1024 * 1024), 2),
            "buffer_size": len(self._write_buffer),
        }

    async def close(self):
        """Flush buffers and close database."""
        if self._db:
            await self._flush_telemetry()
            await self._db.close()
            self._db = None
        logger.info("TimeSeriesDB closed")
