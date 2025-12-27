"""Text-to-speech helpers using OpenAI Text-to-Speech API.

Uses OpenAI TTS API to convert text to speech and save as audio file.
Falls back to silent WAV if API call fails.
"""
import logging
import os
import wave
import struct
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def synthesize_text(text: str, out_wav: str, voice: Optional[str] = None) -> bool:
    """Convert text to speech using OpenAI TTS API and save as WAV file.
    
    Args:
        text: Text to convert to speech
        out_wav: Output file path (will be saved as MP3, then converted to WAV if needed)
        voice: Voice to use (alloy, echo, fable, onyx, nova, shimmer). Defaults to 'alloy'
    
    Returns:
        True if synthesis succeeded, False otherwise
    """
    if not text:
        logger.warning("Empty text provided for synthesis")
        return False
    
    # Get voice from parameter or default to 'alloy'
    if not voice:
        voice = "alloy"
    
    # Get API key
    api_key = os.environ.get("OPENAI_API_TOKEN")
    if not api_key:
        logger.error("OPENAI_API_TOKEN not set in environment variables")
        return False
    
    try:
        # Use new OpenAI SDK (v1.0+)
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        logger.info(f"Using OpenAI TTS API with voice '{voice}' to synthesize: {text[:50]}...")
        
        # OpenAI TTS API outputs MP3 by default
        # We'll save as MP3 first, then convert to WAV if needed
        out_mp3 = str(Path(out_wav).with_suffix('.mp3'))
        
        response = client.audio.speech.create(
            model="tts-1",  # Use "tts-1-hd" for higher quality (slower, more expensive)
            voice=voice,
            input=text
        )
        
        # Stream response to file
        logger.info(f"Streaming TTS response to {out_mp3}...")
        response.stream_to_file(out_mp3)
        
        # Verify MP3 was created
        if not os.path.exists(out_mp3):
            logger.error(f"MP3 file was not created at {out_mp3}")
            return False
        
        logger.info(f"MP3 file created successfully: {out_mp3}")
        
        # Convert MP3 to WAV if output path requires WAV
        if out_wav.endswith('.wav') and out_mp3 != out_wav:
            logger.info(f"Converting MP3 to WAV: {out_mp3} -> {out_wav}")
            convert_success = _convert_mp3_to_wav(out_mp3, out_wav)
            if convert_success and os.path.exists(out_wav):
                # Remove MP3 file after successful conversion
                try:
                    os.remove(out_mp3)
                    logger.info(f"Removed temporary MP3 file: {out_mp3}")
                except Exception as e:
                    logger.warning(f"Could not remove MP3 file: {e}")
            elif not convert_success:
                logger.warning(f"MP3 to WAV conversion failed, but MP3 file exists at {out_mp3}")
                # If conversion fails but MP3 exists, return True anyway
                return True
        elif out_mp3 != out_wav:
            # If output path is not WAV, just rename
            if os.path.exists(out_mp3):
                try:
                    os.rename(out_mp3, out_wav)
                    logger.info(f"Renamed {out_mp3} to {out_wav}")
                except Exception as e:
                    logger.error(f"Could not rename file: {e}")
                    return False
        
        # Final check
        final_path = out_wav if out_wav.endswith('.wav') else out_mp3
        if os.path.exists(final_path):
            file_size = os.path.getsize(final_path)
            logger.info(f"OpenAI TTS synthesis successful: {final_path} ({file_size} bytes)")
            return True
        else:
            logger.error(f"Output file was not created at expected path: {final_path}")
            # Check if MP3 exists as fallback
            if os.path.exists(out_mp3):
                logger.info(f"MP3 file exists as fallback: {out_mp3}")
                return True
            return False
            
    except ImportError as e:
        logger.error(f"OpenAI SDK not found or incompatible version: {e}")
        logger.error("Please install: pip install openai>=1.0.0")
        return False
    except Exception as e:
        logger.error(f"OpenAI TTS synthesis failed: {str(e)}")
        logger.exception("Full error details:")
        # Create silent WAV as fallback
        _write_silent_wav(Path(out_wav), duration_seconds=1)
        return False


def _convert_mp3_to_wav(mp3_path: str, wav_path: str) -> bool:
    """Convert MP3 file to WAV format.
    
    Tries to use pydub if available, otherwise uses ffmpeg via subprocess.
    """
    if not os.path.exists(mp3_path):
        logger.error(f"MP3 file does not exist: {mp3_path}")
        return False
    
    # Try pydub first
    pydub_available = False
    try:
        from pydub import AudioSegment
        pydub_available = True
        logger.info(f"Using pydub to convert {mp3_path} to {wav_path}")
        audio = AudioSegment.from_mp3(mp3_path)
        audio.export(wav_path, format="wav")
        if os.path.exists(wav_path):
            logger.info(f"Successfully converted {mp3_path} to {wav_path} using pydub")
            return True
        else:
            logger.error(f"Conversion completed but WAV file not found: {wav_path}")
            return False
    except ImportError:
        logger.info("pydub not available, trying ffmpeg directly...")
    except Exception as pydub_error:
        # pydub may be installed but ffmpeg might be missing
        error_msg = str(pydub_error).lower()
        if "ffmpeg" in error_msg or "decoder" in error_msg or "no such file" in error_msg:
            logger.warning(f"pydub requires ffmpeg: {pydub_error}. Trying direct ffmpeg...")
        else:
            logger.error(f"pydub conversion failed: {pydub_error}")
            # Try ffmpeg as fallback
    
    # Fallback to direct ffmpeg subprocess
    try:
        import subprocess
        logger.info(f"Using ffmpeg directly to convert {mp3_path} to {wav_path}")
        result = subprocess.run(
            ["ffmpeg", "-i", mp3_path, "-y", wav_path],
            check=True,
            capture_output=True,
            text=True
        )
        if os.path.exists(wav_path):
            logger.info(f"Successfully converted {mp3_path} to {wav_path} using ffmpeg")
            return True
        else:
            logger.error(f"ffmpeg conversion completed but WAV file not found: {wav_path}")
            return False
    except subprocess.CalledProcessError as e:
        logger.error(f"ffmpeg conversion failed: {e.stderr if e.stderr else 'Unknown error'}")
        return False
    except FileNotFoundError:
        logger.error("ffmpeg not found in PATH. Please install ffmpeg to convert MP3 to WAV.")
        logger.error("Windows: Download from https://ffmpeg.org/download.html and add to PATH")
        logger.error("Linux: sudo apt-get install ffmpeg")
        logger.error("macOS: brew install ffmpeg")
        return False
    except Exception as e:
        logger.error(f"Unexpected error during ffmpeg conversion: {e}")
        return False


def _write_silent_wav(path: Path, duration_seconds: int = 1):
    """Write a silent WAV file as placeholder."""
    fs = 16000
    nframes = int(duration_seconds * fs)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        silence = struct.pack('<h', 0) * nframes
        wf.writeframes(silence)
