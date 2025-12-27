"""
Configuration and paths used by the src package.
Loads environment variables from .env when available.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# --- Load .env file ---
ROOT = Path(__file__).resolve().parents[1]
dotenv_path = ROOT / ".env"
load_dotenv(dotenv_path)

# --- Assets directory ---
ASSETS_DIR = Path(os.environ.get("MV_ASSETS_DIR", ROOT / "assets"))

# --- Wake word file ---
WAKE_WORD_FILE = Path(os.environ.get("WAKE_WORD_FILE", "")).resolve()
if not WAKE_WORD_FILE.is_absolute():
    WAKE_WORD_FILE = ROOT / os.environ.get(
        "WAKE_WORD_FILE", "assets/models/Hey-Monday_en_windows_v3_0_0.ppn"
    )

# --- Sounds ---
LISTENING_WAV = ASSETS_DIR / "sounds" / "listening.wav"

# --- Prompts directory ---
PROMPTS_DIR = ASSETS_DIR / "prompts"

# --- Flags ---
OPENAI_API_TOKEN = os.environ.get("OPENAI_API_TOKEN")  # token của bạn
# Auto-enable OpenAI if API token is present, otherwise check USE_OPENAI env var
USE_OPENAI = bool(OPENAI_API_TOKEN) or os.environ.get("USE_OPENAI", "0").lower() in ("1", "true")

# --- TTS engine choice ---
TTS_ENGINE = os.environ.get("MV_TTS_ENGINE", "pyttsx3")

# --- Recording ---
DEFAULT_RECORD_SECONDS = int(os.environ.get("MV_RECORD_SECONDS", "4"))


# --- Utility ---
def ensure_assets_dir():
    if not ASSETS_DIR.exists():
        return False
    return True


# --- Debug helper ---
def print_debug_env():
    print(f"USE_OPENAI = {USE_OPENAI}")
    print(f"OPENAI_API_TOKEN = {OPENAI_API_TOKEN}")
    print(f"ASSETS_DIR = {ASSETS_DIR}")
    print(f"WAKE_WORD_FILE = {WAKE_WORD_FILE}")
