"""
Data Retention Manager
======================
Automatically purges old telemetry data based on retention policy.
Runs as a background task alongside the main processing loop.
"""

import asyncio
import time
import logging
from datetime import datetime, timedelta

logger = logging.getLogger("nexus.storage.retention")


class DataRetentionManager:
    """Manages data lifecycle: retention, cleanup, and vacuuming."""

    def __init__(self, storage, config: dict):
        self.storage = storage
        self.retention_days = config.get("retention_days", 30)
        self.vacuum_interval = config.get("vacuum_interval", 86400)
        self._last_vacuum = time.time()

    async def run(self):
        """Background loop for periodic cleanup."""
        logger.info(f"Data retention manager started (retention={self.retention_days}d)")
        
        while True:
            try:
                await asyncio.sleep(3600)  # Check hourly
                await self._cleanup_old_data()
                
                now = time.time()
                if now - self._last_vacuum >= self.vacuum_interval:
                    await self._vacuum()
                    self._last_vacuum = now
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Retention manager error: {e}")
                await asyncio.sleep(60)

    async def _cleanup_old_data(self):
        """Remove telemetry data older than retention period."""
        if not self.storage._db:
            return
        
        cutoff = time.time() - (self.retention_days * 86400)
        
        try:
            cursor = await self.storage._db.execute(
                "DELETE FROM telemetry WHERE timestamp < ?", (cutoff,)
            )
            deleted = cursor.rowcount
            
            cursor = await self.storage._db.execute(
                "DELETE FROM alerts WHERE timestamp < ? AND acknowledged=1",
                (cutoff,)
            )
            alerts_deleted = cursor.rowcount
            
            await self.storage._db.commit()
            
            if deleted > 0 or alerts_deleted > 0:
                logger.info(
                    f"Retention cleanup: removed {deleted} telemetry, "
                    f"{alerts_deleted} acknowledged alerts"
                )
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")

    async def _vacuum(self):
        """Reclaim disk space after deletions."""
        if not self.storage._db:
            return
        try:
            await self.storage._db.execute("VACUUM")
            logger.info("Database vacuumed successfully")
        except Exception as e:
            logger.error(f"Vacuum failed: {e}")
