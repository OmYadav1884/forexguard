"""
producer.py — ForexGuard Event Producer
Simulates real-time event streaming by pushing events into the queue.
"""

import time
import threading
import logging
from typing import Optional
import pandas as pd

from streaming.queue_manager import put_event, queue_size

logger = logging.getLogger(__name__)


class EventProducer(threading.Thread):
    """
    Simulates a real-time event stream by reading from a DataFrame
    and pushing events into the shared queue at a configurable rate.
    """

    def __init__(
        self,
        events: pd.DataFrame,
        events_per_second: float = 100.0,
        max_events: Optional[int] = None,
        daemon: bool = True,
    ) -> None:
        """
        Initialize the producer.

        Args:
            events: DataFrame of events to stream.
            events_per_second: Throughput rate (events/sec).
            max_events: Optional cap on events to produce.
            daemon: Run as daemon thread (auto-exits when main exits).
        """
        super().__init__(daemon=daemon)
        self.events = events
        self.events_per_second = events_per_second
        self.max_events = max_events or len(events)
        self.sleep_interval = 1.0 / events_per_second
        self._stop_event = threading.Event()
        self.produced_count = 0

    def run(self) -> None:
        """Stream events into the queue."""
        logger.info(f"[Producer] Starting — {self.max_events:,} events @ {self.events_per_second}/sec")

        for idx, row in self.events.head(self.max_events).iterrows():
            if self._stop_event.is_set():
                break

            event = row.to_dict()

            # Retry if queue is full
            while not put_event(event):
                logger.warning(f"[Producer] Queue full ({queue_size()} items), waiting...")
                time.sleep(0.1)

            self.produced_count += 1

            if self.produced_count % 1000 == 0:
                logger.info(f"[Producer] Produced {self.produced_count:,} events | Queue: {queue_size()}")

            time.sleep(self.sleep_interval)

        logger.info(f"[Producer] Done — produced {self.produced_count:,} events total")

    def stop(self) -> None:
        """Signal the producer to stop."""
        self._stop_event.set()


def run_producer(
    events: pd.DataFrame,
    events_per_second: float = 500.0,
    max_events: Optional[int] = None,
) -> EventProducer:
    """
    Start the producer in a background thread.

    Args:
        events: Event DataFrame to stream.
        events_per_second: Streaming throughput.
        max_events: Optional cap on events produced.

    Returns:
        Running EventProducer thread.
    """
    producer = EventProducer(events, events_per_second, max_events)
    producer.start()
    return producer