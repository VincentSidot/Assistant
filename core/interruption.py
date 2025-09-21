# core/interruption.py
import threading
import time
from contextlib import contextmanager


class InterruptionCoordinator:
    """
    Edge-triggered, debounced interruption signaling.
    - trigger(): increments a generation id and sets a short-lived event.
    - stages read generation() and compare to their last_seen to react once per edge.
    - event auto-clears after pulse_ms; stages NEVER clear it.
    """

    def __init__(self, pulse_ms: int = 200, debounce_ms: int = 120):
        self._event = threading.Event()
        self._gen = 0
        self._lock = threading.Lock()
        self._last_fire = 0.0
        self._debounce = debounce_ms / 1000.0
        self._pulse_ms = pulse_ms
        self._timer: threading.Timer | None = None

        # NEW: “busy” set to know if there’s something to interrupt
        self._busy: set[str] = set()

    # -------- busy/armed API --------
    def set_busy(self, name: str, active: bool) -> None:
        """Mark a stage as currently producing output (LLM/TTS)."""
        with self._lock:
            if active:
                self._busy.add(name)
            else:
                self._busy.discard(name)

    def is_busy(self) -> bool:
        with self._lock:
            return len(self._busy) > 0

    @contextmanager
    def busy(self, name: str):
        """Context manager to mark a stage busy while yielding output."""
        self.set_busy(name, True)
        try:
            yield
        finally:
            self.set_busy(name, False)

    # -------- interruption signaling (edge + level) --------
    def _schedule_clear(self):
        if hasattr(self, "_timer") and self._timer:
            self._timer.cancel()
        t = threading.Timer(self._pulse_ms / 1000.0, self._event.clear)
        t.daemon = True
        t.start()
        self._timer = t

    def trigger_interruption(self) -> int:
        now = time.time()
        with self._lock:
            if now - self._last_fire < self._debounce:
                return self._gen
            self._last_fire = now
            self._gen += 1
            self._event.set()
            self._schedule_clear()
            return self._gen

    def is_interrupted(self) -> bool:
        return self._event.is_set()

    def generation(self) -> int:
        with self._lock:
            return self._gen

    def clear_interruption(self):  # keep for compatibility (avoid using in stages)
        self._event.clear()

    @contextmanager
    def pulse(self):
        self.trigger_interruption()
        try:
            yield
        finally:
            # auto-clear timer will clear soon; explicit clear is harmless
            self._event.clear()
