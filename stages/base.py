"""Base stage for the voice assistant pipeline."""

import contextlib
import queue
import threading

from collections.abc import Iterator
import traceback
from typing import Optional, Union

from core.interruption import InterruptionCoordinator
from core.types import EOF
from logger import get_logger


class Stage:
    def __init__(
        self,
        name: str,
        in_q: Optional[queue.Queue],
        out_q: Optional[queue.Queue],
        expected_input_class: Optional[type] = None,
        expected_output_class: Optional[type] = None,
        interruption_coordinator: Optional[InterruptionCoordinator] = None,
        should_listen_for_interrupt: bool = True,
    ):
        self.name: str = name
        self.in_q: Optional[queue.Queue] = in_q
        self.out_q: Optional[queue.Queue] = out_q
        self._thr: Optional[threading.Thread] = None

        self._interruption_coordinator: InterruptionCoordinator = (
            interruption_coordinator
        )
        self._last_interrupt_seen: int = 0
        self._should_listen_for_interrupt: bool = should_listen_for_interrupt

        self.__expected_input_type: Optional[type] = expected_input_class
        self.__expected_output_type: Optional[type] = expected_output_class

        self._logger = get_logger(level="DEBUG", name=self.__class__.__name__)
        self._stop = threading.Event()

    @property
    def logger(self):
        return self._logger

    @property
    def should_run(self):
        return not self._stop.is_set()

    @property
    def is_running(self):
        return self._thr is not None and self._thr.is_alive()

    def start(self):
        if self.is_running:
            self._logger.warning("Stage is already running; start() ignored.")
            return
        self._thr = threading.Thread(target=self.run, name=self.name, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        # push sentinel downstream to help unwinding
        if self.out_q is not None:
            try:
                self.out_q.put_nowait(EOF)
            except Exception:
                pass

    def join(self):
        if self._thr:
            self._thr.join()

    @contextlib.contextmanager
    def _busy(self):
        if self._interruption_coordinator:
            with self._interruption_coordinator.busy(self.name):
                yield
        else:
            yield

    def _is_busy(self) -> bool:
        """Check if this stage is currently busy (producing output)."""
        return bool(
            self._interruption_coordinator
            and self.name in self._interruption_coordinator._busy
        )

    def _interrupted_level(self) -> bool:
        """Short-lived level (stop ongoing work ASAP)."""
        return bool(
            self._interruption_coordinator
            and self._should_listen_for_interrupt
            and self._interruption_coordinator.is_interrupted()
        )

    def _interruption_edge(self) -> bool:
        """Rising-edge detection (react once per trigger)."""
        if not self._interruption_coordinator or not self._should_listen_for_interrupt:
            return False
        gen = self._interruption_coordinator.generation()
        if gen != self._last_interrupt_seen:
            self._last_interrupt_seen = gen
            return True
        return False

    def _interrupt(self):
        if self._interruption_coordinator:
            self.logger.debug("Triggering interruption.")
            self._interruption_coordinator.trigger_interruption()

    def _clear_interruption(self):
        """Handle interruption edge: drain input if needed. Do NOT clear the flag."""
        if self._interruption_edge():
            # Optional: drain input queue aggressively to drop stale work
            if self.in_q is not None:
                try:
                    while True:
                        self.in_q.get_nowait()
                except queue.Empty:
                    pass
            self.logger.debug("Interruption edge handled: input drained.")

    def _should_interrupt(self):
        """Compatibility shim; returns level without clearing."""
        return self._interrupted_level()

    def _interrupt(self):
        if self._interruption_coordinator:
            self.logger.debug("Triggering interruption.")
            self._interruption_coordinator.trigger_interruption()

    def on_interruption(self):
        """Optional hook called when an interruption is triggered."""
        pass

    def _try_recv(self):
        if self.__expected_input_type is None:
            raise RuntimeError(
                f"This stage does not expect any input. From {self.name}"
            )
        if self.in_q is None:
            raise RuntimeError(
                f"This stage does not have an input queue. From {self.name}"
            )

        try:
            item = self.in_q.get(timeout=0.1)
            if item is None:
                # Ignore None items
                return None

            if item is EOF:
                if self.out_q is not None:
                    # Propagate EOF downstream if applicable
                    try:
                        self.out_q.put_nowait(EOF)
                    except Exception:
                        pass
                return EOF

            if not isinstance(item, self.__expected_input_type):
                self.logger.warning(f"Unexpected item type: {type(item)}")
                return None

            return item
        except queue.Empty:
            return None

    def _send(self, item):
        if self.__expected_output_type is None:
            raise RuntimeError(
                f"This stage does not produce any output. From {self.name}"
            )
        if self.out_q is None:
            raise RuntimeError(
                f"This stage does not have an output queue. From {self.name}"
            )

        if item is not None:
            if not isinstance(item, self.__expected_output_type):
                self.logger.error(f"Unexpected item type: {type(item)}")
                return
            self.out_q.put(item)

    @contextlib.contextmanager
    def context(self):
        """Optional context manager for resources. Subclasses may override."""
        yield

    def run(self):
        self.prepare()
        with self.context():
            while self.should_run:
                self._clear_interruption()
                item = self._try_recv()
                if item is None:
                    continue
                if item is EOF:
                    try:
                        self.on_eof()
                    except Exception as e:
                        self.logger.error(f"Error in on_eof: {e}")
                    break
                try:
                    # If a new edge arrived *just now*, skip this item
                    if self._interruption_edge() or self._interrupted_level():
                        self.logger.debug("Interruption detected, skipping item.")
                        self.on_interruption()
                        continue
                    with self._busy():
                        result_iterator = self.do_work(item)

                        if result_iterator is None:
                            continue  # Nothing to send
                        elif isinstance(result_iterator, Iterator):
                            for result in result_iterator:
                                if (
                                    self._interrupted_level()
                                    or self._interruption_edge()
                                ):
                                    self.logger.debug(
                                        "Interruption detected, stopping work."
                                    )
                                    self.on_interruption()
                                    break
                                self._send(result)
                        else:
                            # Fallback: try to iterate over it (any iterable)
                            try:
                                for result in result_iterator:
                                    if (
                                        self._interrupted_level()
                                        or self._interruption_edge()
                                    ):
                                        self.logger.debug(
                                            "Interruption detected, stopping work."
                                        )
                                        self.on_interruption()
                                        break
                                    self._send(result)
                            except TypeError:
                                self.logger.error(
                                    "do_work returned a non-iterator/non-iterable."
                                )
                except Exception as e:
                    self.logger.error(f"Error processing item: {e}")

                    self.logger.debug(traceback.format_exc())

                    continue

    def do_work(self, item: object) -> Union[Iterator[object], None]:
        """Override this method with the main work of the stage."""
        _ = item  # To avoid unused variable warning --- IGNORE ---
        raise NotImplementedError(
            "Subclasses must implement do_work method or override run."
        )

    def on_eof(self):
        """Optional hook to flush state on EOF (e.g., emit pending buffers)."""
        pass

    def prepare(self):
        """Optional preparation step before running the stage."""
        self.logger.debug("Preparing stage.")
