"""Alarm handler: schedules an alarm callback."""
import threading
import logging
from datetime import datetime, timedelta
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class Alarm:
    def __init__(self):
        self._timers = []

    def set_alarm_in(self, seconds: int, callback: Callable, *args, **kwargs) -> threading.Timer:
        t = threading.Timer(seconds, callback, args=args, kwargs=kwargs)
        t.start()
        self._timers.append(t)
        logger.info("Alarm set in %s seconds", seconds)
        return t

    def set_alarm_at(self, when: datetime, callback: Callable, *args, **kwargs) -> Optional[threading.Timer]:
        now = datetime.now()
        if when <= now:
            logger.warning("Alarm time is in the past")
            return None
        delta = (when - now).total_seconds()
        return self.set_alarm_in(int(delta), callback, *args, **kwargs)

    def cancel_all(self):
        for t in self._timers:
            t.cancel()
        self._timers.clear()
