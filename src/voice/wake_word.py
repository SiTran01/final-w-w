"""Wake-word support.

This module provides wake word detection and audio recording functionality using Picovoice's
Porcupine wake word engine and PvRecorder for audio capture.
"""

import logging
import os
import wave
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

try:
    import pvporcupine
    from pvrecorder import PvRecorder
    _HAS_PICO = True
except Exception:
    _HAS_PICO = False


class PicovoiceWakeWord:
    """Wake-word detector using pvporcupine + pvrecorder."""

    def __init__(self, keyword_path: Optional[str] = None, sensitivity: float = 0.5):
        if not _HAS_PICO:
            raise RuntimeError("pvporcupine/pvrecorder not available")

        from src.config import WAKE_WORD_FILE
        
        # resolve keyword path
        kp = keyword_path or WAKE_WORD_FILE
        if not kp or not Path(kp).exists():
            raise FileNotFoundError(
                f"Wake word file not found at path: {kp}"
            )

        access_key = os.environ.get("PICOVOICE_API_TOKEN")
        if not access_key:
            raise ValueError("PICOVOICE_API_TOKEN not set in environment variables")

        self._keyword_path = kp
        self._sensitivity = float(os.environ.get("PV_SENSITIVITY", sensitivity))

        # create porcupine instance
        self._porcupine = pvporcupine.create(
            access_key=access_key,
            keyword_paths=[self._keyword_path],
            sensitivities=[self._sensitivity]
        )

        # Get default mic
        devices = PvRecorder.get_available_devices()
        device_index = 0
        for i, device in enumerate(devices):
            if "microphone" in device.lower():
                device_index = i
                logger.info(f"Using microphone: {device}")
                break

        self._recorder = PvRecorder(
            device_index=device_index,
            frame_length=self._porcupine.frame_length
        )

    def wait_for_wake(self) -> bool:
        """Wait for wake word detection."""
        logger.info("Listening for wake word...")
        self._recorder.start()
        try:
            while True:
                pcm = self._recorder.read()
                result = self._porcupine.process(pcm)
                if result >= 0:
                    logger.info("Wake word detected!")
                    return True
        except Exception as e:
            logger.error(f"Error in wake word detection: {e}")
            return False
        finally:
            self._recorder.stop()

    def record_audio(self, duration: float = 4.0, output_path: str = "output_audio/recorded_audio.wav") -> Tuple[bool, str]:
        """Record audio for specified duration after wake word detection."""
        try:
            frames = []
            num_frames = int(duration * 16000)  # 16kHz sampling rate
            
            logger.info(f"Recording for {duration} seconds...")
            self._recorder.start()
            
            # Record audio
            while len(frames) < num_frames:
                frame = self._recorder.read()
                frames.extend(frame)
            
            self._recorder.stop()

            # Save as WAV file
            with wave.open(output_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(np.array(frames, dtype=np.int16).tobytes())
            
            logger.info(f"Audio saved to {output_path}")
            return True, output_path

        except Exception as e:
            logger.error(f"Error recording audio: {e}")
            return False, ""


class MockWakeWord:
    """Mock wake word detector: press Enter to trigger."""

    def __init__(self, hint: str = "Press Enter to wake..."):
        self.hint = hint

    def wait_for_wake(self):
        """Wait for user to press Enter."""
        try:
            input(self.hint + "\n")
        except KeyboardInterrupt:
            raise
        logger.info("Wake word triggered (mock)")


def get_wake_detector(prefer_picovoice: bool = True, **kwargs):
    """Factory: returns PicovoiceWakeWord if available, else MockWakeWord."""
    if prefer_picovoice and _HAS_PICO:
        try:
            return PicovoiceWakeWord(**kwargs)
        except Exception as e:
            logger.warning(
                "Failed initializing PicovoiceWakeWord: %s; falling back to mock", e
            )
    return MockWakeWord()
