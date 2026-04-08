"""
MQTT Message Bus
================
Internal message bus using MQTT for publish/subscribe communication
between subsystems. Falls back to in-memory pub/sub if no MQTT
broker is available.
"""

import asyncio
import json
import time
import logging
from typing import Dict, List, Callable, Optional, Any
from collections import defaultdict

logger = logging.getLogger("nexus.messaging")

try:
    import paho.mqtt.client as mqtt
    HAS_MQTT = True
except ImportError:
    HAS_MQTT = False


class MQTTBus:
    """
    MQTT message bus with automatic fallback to in-memory pub/sub.
    All messages are JSON-serialized.
    """

    def __init__(self, config: dict):
        self.config = config
        self.broker_host = config.get("broker_host", "localhost")
        self.broker_port = config.get("broker_port", 1883)
        self.client_id = config.get("client_id", "nexus-edge")
        self.topics = config.get("topics", {})
        self.qos = config.get("qos", 1)
        
        self._client: Optional[mqtt.Client] = None
        self._connected = False
        self._use_memory = False
        
        # In-memory fallback
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._message_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
        self._recent_messages: Dict[str, Any] = {}

    async def connect(self):
        """Connect to MQTT broker or fall back to in-memory."""
        if not HAS_MQTT:
            logger.info("MQTT library not available, using in-memory message bus")
            self._use_memory = True
            return
        
        try:
            self._client = mqtt.Client(
                client_id=self.client_id,
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            )
            self._client.on_connect = self._on_connect
            self._client.on_disconnect = self._on_disconnect
            self._client.on_message = self._on_message
            
            self._client.connect_async(self.broker_host, self.broker_port)
            self._client.loop_start()
            
            # Wait briefly for connection
            await asyncio.sleep(1)
            
            if not self._connected:
                logger.warning("MQTT broker not reachable, using in-memory bus")
                self._use_memory = True
                self._client.loop_stop()
                self._client = None
                
        except Exception as e:
            logger.warning(f"MQTT connection failed: {e}, using in-memory bus")
            self._use_memory = True

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0:
            self._connected = True
            logger.info(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
        else:
            logger.error(f"MQTT connection failed with code {rc}")

    def _on_disconnect(self, client, userdata, flags, rc, properties=None):
        self._connected = False
        if rc != 0:
            logger.warning(f"MQTT disconnected unexpectedly (rc={rc})")

    def _on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
            self._recent_messages[msg.topic] = payload
            
            # Notify in-memory subscribers too
            for callback in self._subscribers.get(msg.topic, []):
                try:
                    callback(msg.topic, payload)
                except Exception as e:
                    logger.error(f"Subscriber callback error: {e}")
        except Exception as e:
            logger.error(f"Message parse error: {e}")

    async def publish(self, topic: str, payload: dict):
        """Publish a message to a topic."""
        message = json.dumps(payload, default=str)
        self._recent_messages[topic] = payload
        
        if self._use_memory or not self._connected:
            # In-memory dispatch
            for callback in self._subscribers.get(topic, []):
                try:
                    callback(topic, payload)
                except Exception as e:
                    logger.error(f"Subscriber error: {e}")
        else:
            try:
                self._client.publish(topic, message, qos=self.qos)
            except Exception as e:
                logger.error(f"MQTT publish error: {e}")

    async def publish_state(self, machine_id: str, result: dict):
        """Publish machine state update."""
        topic_template = self.topics.get("state", "nexus/state/{machine_id}")
        topic = topic_template.replace("{machine_id}", machine_id)
        
        payload = {
            "machine_id": machine_id,
            "state": result.get("state"),
            "confidence": result.get("confidence"),
            "anomaly_score": result.get("anomaly_score"),
            "timestamp": result.get("timestamp", time.time()),
            "probabilities": result.get("probabilities", {}),
        }
        await self.publish(topic, payload)

    async def publish_alert(self, machine_id: str, alert: dict):
        """Publish alert notification."""
        topic_template = self.topics.get("alerts", "nexus/alerts/{machine_id}")
        topic = topic_template.replace("{machine_id}", machine_id)
        await self.publish(topic, alert)

    def subscribe(self, topic: str, callback: Callable):
        """Subscribe to a topic with a callback."""
        self._subscribers[topic].append(callback)
        if self._client and self._connected:
            self._client.subscribe(topic, qos=self.qos)

    def get_latest(self, topic: str) -> Optional[dict]:
        """Get the most recent message on a topic."""
        return self._recent_messages.get(topic)

    def get_all_latest(self) -> dict:
        """Get all recent messages."""
        return dict(self._recent_messages)

    async def disconnect(self):
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
            self._connected = False
        logger.info("MQTT bus disconnected")
