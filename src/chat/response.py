import logging
import os
from typing import Optional

from src.config import USE_OPENAI, OPENAI_API_TOKEN
from src.parser.prompt import load_prompt  # import helper

# --- Setup logger ---
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

class ResponseGenerator:
    def __init__(self, prompt_name: str = "monday", audio_dir: str = "output_audio"):
        self.audio_dir = audio_dir
        os.makedirs(audio_dir, exist_ok=True)

        # Load prompt JSON
        prompt_data = load_prompt(prompt_name)
        if prompt_data:
            self.system_prompt = prompt_data.get("role", "You are a helpful assistant.")
            self.voice = prompt_data.get("voice", "alloy")  # Get voice from prompt config
            logger.info(f"Loaded system prompt and voice from {prompt_name}.json")
        else:
            self.system_prompt = "You are a helpful assistant."
            self.voice = "alloy"  # Default voice
            logger.info(f"Prompt {prompt_name}.json not found, using default system prompt")

    def generate(self, text: str) -> str:
        if not text:
            return "Tôi không nghe rõ, bạn có thể nói lại được không?"

        # Always try to use OpenAI if API token exists
        api_token = os.environ.get("OPENAI_API_TOKEN")
        has_api_token = bool(api_token)
        
        logger.info(f"API Token check: has_token={has_api_token}, USE_OPENAI={USE_OPENAI}")
        
        if not has_api_token:
            logger.warning("OPENAI_API_TOKEN not found! Please set it in .env file or environment variables.")
            response_text = "Xin chào! Vui lòng cấu hình OPENAI_API_TOKEN để sử dụng tính năng này."
        else:
            try:
                # Try new OpenAI SDK (v1.0+)
                try:
                    from openai import OpenAI
                    client = OpenAI(api_key=api_token)
                    model = os.environ.get("GPT_MODEL", "gpt-3.5-turbo")

                    messages = [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": text},
                    ]

                    logger.info(f"Calling OpenAI API with model {model}")
                    resp = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=256,
                    )
                    response_text = resp.choices[0].message.content.strip()
                    logger.info(f"OpenAI API response received")
                except ImportError:
                    # Fallback to old OpenAI SDK
                    import openai
                    openai.api_key = api_token
                    model = os.environ.get("GPT_MODEL", "gpt-3.5-turbo")

                    messages = [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": text},
                    ]

                    logger.info(f"Calling OpenAI API (legacy) with model {model}")
                    resp = openai.ChatCompletion.create(
                        model=model,
                        messages=messages,
                        max_tokens=256,
                    )
                    response_text = resp.choices[0].message.content.strip()
                    logger.info(f"OpenAI API response received")
            except Exception as e:
                logger.exception("OpenAI call failed: %s", e)
                response_text = f"Xin lỗi, tôi không thể tạo phản hồi. Lỗi: {str(e)[:50]}"

        self._text_to_speech(response_text)
        logger.info(f"GPT Reply: {response_text}")
        return response_text

    def _text_to_speech(self, text: str) -> None:
        """Convert text to speech using OpenAI TTS API."""
        try:
            from src.voice.synthesize import synthesize_text
            
            # Use WAV format for audio_files directory to ensure compatibility
            audio_file_path = os.path.join(self.audio_dir, "response.wav")
            
            # Synthesize using OpenAI TTS with voice from prompt config
            # synthesize_text will create MP3 first, then convert to WAV
            success = synthesize_text(text, audio_file_path, voice=self.voice)
            
            if success:
                # Verify file exists
                if os.path.exists(audio_file_path):
                    file_size = os.path.getsize(audio_file_path)
                    BLUE = "\033[94m"
                    RESET = "\033[0m"
                    logger.info(f"{BLUE}Audio file saved at {audio_file_path} ({file_size} bytes){RESET}")
                else:
                    # Check if MP3 version exists
                    mp3_path = os.path.join(self.audio_dir, "response.mp3")
                    if os.path.exists(mp3_path):
                        logger.info(f"MP3 file exists at {mp3_path}, WAV conversion may have failed")
                    else:
                        logger.error("Audio file was not created")
            else:
                logger.error("Failed to synthesize speech")
        except Exception as e:
            logger.exception("Failed to convert text to speech: %s", e)
