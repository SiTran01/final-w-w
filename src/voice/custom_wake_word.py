import os
import sys
import logging
import time
import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T
from collections import deque

# --- IMPORT THƯ VIỆN ÂM THANH ---
try:
    import winsound # Windows only
except ImportError:
    winsound = None

try:
    import pyaudio
except ImportError:
    print("❌ LỖI: Cần cài PyAudio (pip install pyaudio)")
    sys.exit(1)

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

# ==========================================
# 1. MODEL DEFINITION (DUY NHẤT)
# ==========================================
class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1))
        )
    def forward(self, x): return self.conv(x.unsqueeze(1)).view(x.size(0), -1)

class LSTMBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 64, 2, batch_first=True, bidirectional=True)
    def forward(self, x):
        x = x.transpose(1, 2)
        _, (h, _) = self.lstm(x)
        return torch.cat([h[-2], h[-1]], dim=1)

class AmazonGatedModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.cnn = CNNBackbone()
        self.lstm = LSTMBackbone()
        self.gate_cnn = nn.Linear(128, 128)
        self.gate_lstm = nn.Linear(128, 128)
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, mfcc, mel):
        c = self.cnn(mel)
        l = self.lstm(mfcc)
        g_c = torch.sigmoid(self.gate_cnn(c))
        g_l = torch.sigmoid(self.gate_lstm(l))
        fused = torch.cat([c * g_c, l * g_l], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# 2. STREAMING ENGINE (STRICT MODE)
# ==========================================
class CustomWakeWord:
    SAMPLE_RATE = 16000
    TARGET_LENGTH = 16000
    CHUNK = 1600 
    
    def __init__(self, model_path="amazon_best_model.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # --- KIỂM TRA FILE MODEL ---
        if not os.path.exists(model_path):
            logger.error(f"❌ KHÔNG TÌM THẤY FILE MODEL: '{model_path}'")
            logger.error("👉 Vui lòng copy file .pth vào đúng thư mục hoặc train lại!")
            sys.exit(1) # DỪNG CHƯƠNG TRÌNH NGAY LẬP TỨC

        # Load Model
        try:
            self.model = AmazonGatedModel(num_classes=4).to(self.device)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            logger.info(f"✅ Đã load model thành công: {model_path}")
        except Exception as e:
            logger.error(f"❌ File model bị lỗi hoặc không khớp kiến trúc: {e}")
            sys.exit(1)

        # Transforms
        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(self.device)
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(self.device)
        self.p = pyaudio.PyAudio()
        self.stream = None

    def _play_sound(self):
        """Hàm phát âm thanh"""
        sound_path = "assets/sounds/listening.wav"
        if os.path.exists(sound_path) and winsound:
            winsound.PlaySound(sound_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        elif winsound:
            winsound.Beep(1000, 200)
        else:
            print("\a")

    def _preprocess(self, audio_tensor):
        mfcc = self.mfcc_t(audio_tensor)
        mel = self.mel_t(audio_tensor)
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-9)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)
        return mfcc.unsqueeze(0), mel.unsqueeze(0)

    def run(self):
        if self.stream is None:
            self.stream = self.p.open(format=pyaudio.paInt16, channels=1, rate=self.SAMPLE_RATE, input=True, frames_per_buffer=self.CHUNK)
            
        rolling_buffer = deque(maxlen=15)
        prob_history = deque(maxlen=3)
        
        is_triggered = False
        post_trigger_count = 0
        CLASS_NAMES = ["NOISE ", "CENTER", "START ", "END   "]
        
        logger.info("🎤 Đang lắng nghe... (Press Ctrl+C to stop)")

        try:
            while True:
                data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                rolling_buffer.append(np.frombuffer(data, dtype=np.int16))
                if len(rolling_buffer) < 10: continue
                
                full_clip = np.concatenate(rolling_buffer)
                input_tensor = torch.from_numpy(full_clip[-self.TARGET_LENGTH:].astype(np.float32) / 32768.0).to(self.device)
                
                # Chỉ xử lý khi đủ độ dài
                if input_tensor.size(0) < 16000: continue
                
                with torch.no_grad():
                    mfcc, mel = self._preprocess(input_tensor)
                    logits = self.model(mfcc, mel)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    
                prob_history.append(probs)
                avg_probs = np.mean(prob_history, axis=0)
                p_noise, p_center, p_start, p_end = avg_probs

                # LOGGING THANH BAR
                if p_center > 0.1 or is_triggered:
                    log_str = "🔍 "
                    for idx, p in enumerate(avg_probs): 
                        bar = "█" * int(p * 5)
                        log_str += f"{CLASS_NAMES[idx]}: {bar:<5} {int(p*100):2d}% | "
                    logger.info(log_str)

                # TRIGGER LOGIC
                if not is_triggered:
                    if p_center >= 0.78: # Ngưỡng trigger
                        logger.info(f"\n⚡ DETECTED! (Conf: {p_center:.1%})")
                        is_triggered = True
                        post_trigger_count = 0
                else:
                    post_trigger_count += 1
                    if post_trigger_count >= 3: 
                        logger.info("✅ WAKE WORD CONFIRMED.")
                        self._play_sound() 
                        
                        # Reset
                        rolling_buffer.clear()
                        prob_history.clear()
                        is_triggered = False
                        time.sleep(0.5)

        except KeyboardInterrupt:
            logger.info("🛑 Đã dừng chương trình.")
            self.stream.stop_stream()
            self.stream.close()
            self.p.terminate()

if __name__ == "__main__":
    # Đảm bảo file .pth nằm cùng thư mục hoặc sửa đường dẫn bên dưới
    engine = CustomWakeWord(model_path="amazon_best_model.pth")
    engine.run()