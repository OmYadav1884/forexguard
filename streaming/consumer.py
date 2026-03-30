"""
consumer.py — ForexGuard Event Consumer
Pulls events from the queue and forwards them for feature engineering.
"""

import time
import threading
import logging
from typing import Callable, Optional, Dict, Any, List

from streaming.queue_manager import get_event, mark_done, is_empty

logger = logging.getLogger(__name__)


class EventConsumer(threading.Thread):
    """
    Pulls events from the shared queue and processes them through
    a configurable callback (e.g. feature engineering pipeline).
    """

    def __init__(
        self,
        callback: Callable[[List[Dict[str, Any]]], None],
        batch_size: int = 50,
        idle_timeout: float = 2.0,
        daemon: bool = True,
    ) -> None:
        """
        Initialize the consumer.

        Args:
            callback: Function called with each batch of events.
            batch_size: Number of events to collect before processing.
            idle_timeout: Seconds to wait before flushing a partial batch.
            daemon: Run as daemon thread.
        """
        super().__init__(daemon=daemon)
        self.callback = callback
        self.batch_size = batch_size
        self.idle_timeout = idle_timeout
        self._stop_event = threading.Event()
        self.consumed_count = 0
        self.batch_count = 0

    def run(self) -> None:
        """Continuously consume events from the queue."""
        logger.info(f"[Consumer] Starting — batch_size={self.batch_size}")
        batch: List[Dict[str, Any]] = []
        last_flush = time.time()

        while not self._stop_event.is_set():
            event = get_event(block=True, timeout=0.5)

            if event is not None:
                batch.append(event)
                mark_done()
                self.consumed_count += 1

            # Flush when batch is full or idle timeout reached
            should_flush = (
                len(batch) >= self.batch_size
                or (batch and (time.time() - last_flush) >= self.idle_timeout)
            )

            if should_flush and batch:
                self._process_batch(batch)
                batch = []
                last_flush = time.time()

        # Drain remaining events
        while not is_empty():
            event = get_event(block=False)
            if event:
                batch.append(event)
                mark_done()
                self.consumed_count += 1

        if batch:
            self._process_batch(batch)

        logger.info(f"[Consumer] Done — consumed {self.consumed_count:,} events in {self.batch_count} batches")

    def _process_batch(self, batch: List[Dict[str, Any]]) -> None:
        """Process a batch of events through the callback."""
        self.batch_count += 1
        try:
            self.callback(batch)
            if self.batch_count % 10 == 0:
                logger.info(f"[Consumer] Processed {self.consumed_count:,} events ({self.batch_count} batches)")
        except Exception as e:
            logger.error(f"[Consumer] Batch processing error: {e}", exc_info=True)

    def stop(self) -> None:
        """Signal the consumer to stop after draining the queue."""
        self._stop_event.set()


def run_consumer(
    callback: Callable[[List[Dict[str, Any]]], None],
    batch_size: int = 50,
    idle_timeout: float = 2.0,
) -> EventConsumer:
    """
    Start the consumer in a background thread.

    Args:
        callback: Processing function for event batches.
        batch_size: Batch size for processing.
        idle_timeout: Flush timeout in seconds.

    Returns:
        Running EventConsumer thread.
    """
    consumer = EventConsumer(callback, batch_size, idle_timeout)
    consumer.start()
    return consumer