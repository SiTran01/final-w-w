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
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

# ==========================================
# 1. MODEL DEFINITION (KHỚP FILE TRAIN 2 CLASS)
# ==========================================
class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        # Dùng Sequential y hệt file train 2 class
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
    def __init__(self, num_classes=2):
        super().__init__()
        self.cnn = CNNBackbone(); self.lstm = LSTMBackbone()
        self.gate_cnn = nn.Linear(128, 128); self.gate_lstm = nn.Linear(128, 128)
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, mfcc, mel):
        c, l = self.cnn(mel), self.lstm(mfcc)
        fused = torch.cat([c * torch.sigmoid(self.gate_cnn(c)), l * torch.sigmoid(self.gate_lstm(l))], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# 2. STREAMING ENGINE (2 CLASS VERSION)
# ==========================================
class CustomWakeWord:
    SAMPLE_RATE = 16000
    TARGET_LENGTH = 16000
    CHUNK = 1600 
    
    # Ngưỡng bắt (Threshold) cho 2 class
    CONFIDENCE_THRESHOLD = 0.90 

    def __init__(self, model_path="amazon_2class_best.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # --- KIỂM TRA FILE MODEL ---
        if not os.path.exists(model_path):
            logger.error(f"❌ KHÔNG TÌM THẤY FILE MODEL: '{model_path}'")
            logger.error("👉 Vui lòng copy file .pth vào đúng thư mục hoặc train lại!")
            sys.exit(1)

        # Load Model
        try:
            self.model = AmazonGatedModel(num_classes=2).to(self.device)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            logger.info(f"✅ Đã load model 2 Class thành công: {model_path}")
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
        if winsound:
            winsound.Beep(1000, 200) # Beep đơn giản
        else:
            print("\a")

    def _preprocess(self, audio_tensor):
        mfcc = self.mfcc_t(audio_tensor)
        mel = self.mel_t(audio_tensor)
        
        # Instance Normalization (QUAN TRỌNG: Giống hệt file train)
        mfcc = (mfcc - mfcc.mean(dim=(1,2), keepdim=True)) / (mfcc.std(dim=(1,2), keepdim=True) + 1e-9)
        mel = (mel - mel.mean(dim=(1,2), keepdim=True)) / (mel.std(dim=(1,2), keepdim=True) + 1e-9)
        
        return mfcc, mel

    def run(self):
        if self.stream is None:
            self.stream = self.p.open(format=pyaudio.paInt16, channels=1, rate=self.SAMPLE_RATE, input=True, frames_per_buffer=self.CHUNK)
            
        rolling_buffer = deque(maxlen=15)
        prob_history = deque(maxlen=3)
        
        is_triggered = False
        post_trigger_count = 0
        
        # DANH SÁCH CLASS (Khớp logic train: 0=Noise, 1=Wake)
        CLASS_NAMES = ["NOISE", "WAKE "]
        
        logger.info(f"🎤 Đang lắng nghe 2 Class... (Threshold: {self.CONFIDENCE_THRESHOLD})")

        try:
            while True:
                data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                rolling_buffer.append(np.frombuffer(data, dtype=np.int16))
                if len(rolling_buffer) < 10: continue
                
                full_clip = np.concatenate(rolling_buffer)
                
                # Padding hoặc cắt đúng 16000 mẫu
                if len(full_clip) > self.TARGET_LENGTH:
                     input_np = full_clip[-self.TARGET_LENGTH:]
                elif len(full_clip) < self.TARGET_LENGTH:
                     continue
                else:
                     input_np = full_clip

                input_tensor = torch.from_numpy(input_np.astype(np.float32) / 32768.0).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    mfcc, mel = self._preprocess(input_tensor)
                    logits = self.model(mfcc, mel)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    
                prob_history.append(probs)
                avg_probs = np.mean(prob_history, axis=0)
                
                # Lấy xác suất từng class
                p_noise = avg_probs[0]
                p_wake = avg_probs[1]

                # LOGGING THANH BAR (Hiển thị cả 2 class cho dễ so sánh)
                # Chỉ in khi có tín hiệu Wake > 10% hoặc đang trong trạng thái trigger
                if p_wake > 0.1 or is_triggered:
                    log_str = "🔍 "
                    for idx, p in enumerate(avg_probs): 
                        bar_len = int(p * 20) # Độ dài thanh bar
                        bar = "█" * bar_len
                        # Đổi màu/kí tự nếu là Wake Word
                        log_str += f"{CLASS_NAMES[idx]}: {bar:<20} {int(p*100):3d}% | "
                    
                    # Dùng \r để in đè dòng cũ -> tạo hiệu ứng animation
                    print(f"\r{log_str}", end="", flush=True)

                # TRIGGER LOGIC
                if not is_triggered:
                    if p_wake >= self.CONFIDENCE_THRESHOLD:
                        # Xuống dòng để không bị ghi đè lên thanh bar
                        print(f"\n⚡ DETECTED! (Conf: {p_wake:.1%})")
                        is_triggered = True
                        post_trigger_count = 0
                else:
                    post_trigger_count += 1
                    # Chờ 3 frame liên tiếp để confirm (tránh noise thoáng qua)
                    if post_trigger_count >= 3: 
                        print("\n✅ WAKE WORD CONFIRMED: SEVEN")
                        self._play_sound()
                        
                        # --- RESET ---
                        rolling_buffer.clear()
                        prob_history.clear()
                        is_triggered = False
                        time.sleep(0.5)
                        print("-" * 60) # Kẻ vạch phân cách

        except KeyboardInterrupt:
            logger.info("\n🛑 Đã dừng chương trình.")
            self.stream.stop_stream()
            self.stream.close()
            self.p.terminate()

if __name__ == "__main__":
    # Đảm bảo tên file đúng với file bạn vừa train
    engine = CustomWakeWord(model_path="amazon_2class_best.pth")
    engine.run()