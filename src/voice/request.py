import logging
from typing import Optional
from src.audio.record import record_to_file
from src.voice.transcription import transcribe_audio
from src.chat.response import ResponseGenerator
from src.voice.synthesize import synthesize_text
import os
import playsound

logger = logging.getLogger(__name__)

def handle_request(record_seconds: int = 4, out_audio: str = "tmp_request.wav") -> Optional[str]:
    """Record, transcribe, generate and synthesize a reply. Returns reply text."""
    record_to_file(record_seconds, out_audio)  # Ghi âm
    text = transcribe_audio(out_audio)          # Chuyển đổi âm thanh thành văn bản
    if not text:
        return None

    gen = ResponseGenerator()                    # Tạo đối tượng ResponseGenerator
    reply = gen.generate(text)                   # Gửi yêu cầu đến API và lấy phản hồi
    
    # Chuyển phản hồi thành âm thanh
    audio_file = "tmp_reply.wav"
    
    # Load voice from prompt config
    from src.parser.prompt import load_prompt
    prompt_data = load_prompt("monday")
    voice = prompt_data.get("voice", "alloy") if prompt_data else "alloy"
    
    if synthesize_text(reply, audio_file, voice=voice):  # Nếu synthesize thành công
        playsound.playsound(audio_file)                  # Phát âm thanh
        
    return reply                                   # Trả lại phản hồi
