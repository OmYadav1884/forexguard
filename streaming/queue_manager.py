"""
queue_manager.py — ForexGuard Shared Event Queue
Thread-safe queue for simulating real-time event streaming.
"""

import queue
import threading
from typing import Optional, Dict, Any

# Global shared event queue
_event_queue: queue.Queue = queue.Queue(maxsize=10_000)
_lock = threading.Lock()


def get_queue() -> queue.Queue:
    """Return the shared event queue instance."""
    return _event_queue


def put_event(event: Dict[str, Any], block: bool = True, timeout: Optional[float] = 5.0) -> bool:
    """
    Push an event onto the queue.

    Args:
        event: Event dictionary to enqueue.
        block: Whether to block if queue is full.
        timeout: Timeout in seconds when blocking.

    Returns:
        True if event was queued, False otherwise.
    """
    try:
        _event_queue.put(event, block=block, timeout=timeout)
        return True
    except queue.Full:
        return False


def get_event(block: bool = True, timeout: Optional[float] = 1.0) -> Optional[Dict[str, Any]]:
    """
    Pull an event from the queue.

    Args:
        block: Whether to block if queue is empty.
        timeout: Timeout in seconds when blocking.

    Returns:
        Event dictionary or None if queue is empty.
    """
    try:
        return _event_queue.get(block=block, timeout=timeout)
    except queue.Empty:
        return None


def queue_size() -> int:
    """Return the current number of events in the queue."""
    return _event_queue.qsize()


def is_empty() -> bool:
    """Return True if the queue is empty."""
    return _event_queue.empty()


def mark_done() -> None:
    """Mark the last dequeued event as processed."""
    _event_queue.task_done()


def join() -> None:
    """Block until all events have been processed."""
    _event_queue.join()