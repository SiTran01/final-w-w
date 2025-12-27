"""Prompt loading helpers.

Loads JSON prompt files from the assets prompts directory (user-managed).
"""
import json
import logging
from pathlib import Path
from typing import Optional

from src.config import PROMPTS_DIR

logger = logging.getLogger(__name__)


def load_prompt(name: str) -> Optional[dict]:
    """Load a prompt JSON by name (without extension). Returns dict or None."""
    p = Path(PROMPTS_DIR) / f"{name}.json"
    if not p.exists():
        logger.warning("Prompt file not found: %s", p)
        return None
    try:
        with open(p, "r", encoding="utf8") as fh:
            return json.load(fh)
    except Exception as e:
        logger.exception("Failed loading prompt %s: %s", name, e)
        return None
