"""Timer handler: convenience for countdown timers."""
import threading
import logging
from typing import Callable

logger = logging.getLogger(__name__)


class Timer:
    def __init__(self):
        self._timer = None

    def start(self, seconds: int, callback: Callable, *args, **kwargs):
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(seconds, callback, args=args, kwargs=kwargs)
        self._timer.start()
        logger.info("Timer started for %s seconds", seconds)

    def cancel(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None
            logger.info("Timer cancelled")
