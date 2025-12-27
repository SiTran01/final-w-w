"""Simple audio playback helpers.

On Windows we prefer winsound for playing WAV files. If winsound
isn't available (unlikely on Windows), this module will try other
options or fall back to a no-op.
"""
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def play_sound(path: str) -> bool:
    """Play a WAV file. Returns True if played (or simulated), False on failure."""
    p = Path(path)
    if not p.exists():
        logger.warning("play_sound: file not found: %s", path)
        return False

    try:
        # Prefer winsound on Windows
        import winsound

        winsound.PlaySound(str(p), winsound.SND_FILENAME)
        return True
    except Exception:
        logger.debug("winsound not available or failed, trying fallback")

    # Try simple cross-platform fallback: play with python -m playsound
    try:
        from playsound import playsound

        playsound(str(p))
        return True
    except Exception:
        logger.debug("playsound fallback not available")

    # Last resort: just log
    logger.info("(mock) playing %s", p)
    return True
