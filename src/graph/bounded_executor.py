"""Thread executor with bounded admission and cancellation-safe capacity accounting."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore


class BoundedExecutor:
    """Bound running plus queued work; running timed-out tasks retain their slot."""

    def __init__(self, max_workers: int, max_pending: int = 0, thread_name_prefix: str = "documind"):
        if max_workers < 1 or max_pending < 0:
            raise ValueError("max_workers must be positive and max_pending cannot be negative.")
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_name_prefix)
        self._capacity = BoundedSemaphore(max_workers + max_pending)

    def submit(self, fn, *args, **kwargs):
        if not self._capacity.acquire(blocking=False):
            return None
        try:
            future = self._executor.submit(fn, *args, **kwargs)
        except Exception:
            self._capacity.release()
            raise
        # Do not release on caller timeout/cancel: a running thread may still be active.
        future.add_done_callback(lambda _future: self._capacity.release())
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)
