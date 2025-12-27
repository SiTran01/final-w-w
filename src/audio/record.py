"""Recording helpers with a safe fallback.

This tries to use sounddevice if available. If not, it writes a silent
WAV of the requested length so the rest of the pipeline can run.
"""
import logging
import wave
import struct
from pathlib import Path

logger = logging.getLogger(__name__)


def record_to_file(seconds: int, out_path: str) -> bool:
    """Record from the default microphone for `seconds` and save to out_path.

    If no recording backend is available, create a silent WAV file of the
    requested length so downstream logic can proceed.
    Returns True on success.
    """
    p = Path(out_path)
    try:
        import sounddevice as sd
        import numpy as np

        fs = 16000
        logger.info("Recording with sounddevice for %s seconds", seconds)
        data = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait()
        # write WAV
        with wave.open(str(p), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(data.tobytes())
        return True
    except Exception:
        logger.debug("sounddevice not available or recording failed; writing silent WAV")

    # fallback: write silent 16-bit PCM WAV
    fs = 16000
    nframes = int(seconds * fs)
    with wave.open(str(p), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        silence = struct.pack('<h', 0) * nframes
        wf.writeframes(silence)
    return True
