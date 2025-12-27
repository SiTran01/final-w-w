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
    print("❌ LỖI: Cần cài PyAudio (sudo apt-get install python3-pyaudio)")
    sys.exit(1)

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

# ==========================================
# 1. MODEL DEFINITION (Giữ nguyên kiến trúc)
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
# 2. STREAMING ENGINE (ĐÃ FIX CHO INT8)
# ==========================================
class CustomWakeWord:
    SAMPLE_RATE = 16000
    TARGET_LENGTH = 16000
    CHUNK = 1600 
    
    def __init__(self, model_path="amazon_int8.pt"): # <--- Mặc định load file INT8
        # 🔥 BẮT BUỘC: Quantized Model phải chạy trên CPU
        self.device = torch.device('cpu') 
        
        if not os.path.exists(model_path):
            logger.error(f"❌ KHÔNG TÌM THẤY FILE MODEL: '{model_path}'")
            logger.error("⚠️ Mày đã copy file 'amazon_int8.pt' vào cùng thư mục chưa?")
            sys.exit(1)

        try:
            # 1. Tạo khung model rỗng (Float32)
            model_fp32 = AmazonGatedModel(num_classes=4).to(self.device)
            
            # 2. "Chuẩn bị" kiến trúc để nhận Int8 (Quan trọng!)
            # Phải gọi lại hàm quantize_dynamic y hệt lúc tạo file nén
            self.model = torch.quantization.quantize_dynamic(
                model_fp32, 
                {nn.LSTM, nn.Linear}, 
                dtype=torch.qint8
            )

            # 3. Load trọng số Int8 vào
            # Thêm weights_only=False để tránh lỗi bảo mật trên PyTorch mới
            self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=False))
            self.model.eval()
            logger.info(f"✅ Đã load Model INT8 thành công: {model_path}")
            
        except Exception as e:
            logger.error(f"❌ Lỗi load model INT8: {e}")
            sys.exit(1)

        # Các bộ biến đổi âm thanh
        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(self.device)
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(self.device)
        self.p = pyaudio.PyAudio()
        self.stream = None

    def _play_sound(self):
        # Trên Linux/RPi thường dùng thư viện os để gọi aplay hoặc beep
        print("\a") # Tiếng beep mặc định hệ thống

    def _preprocess(self, audio_tensor):
        mfcc = self.mfcc_t(audio_tensor)
        mel = self.mel_t(audio_tensor)
        # Chuẩn hóa đơn giản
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
        
        logger.info(f"🎤 Đang lắng nghe với Model INT8... (Latency expected: ~24ms)")

        try:
            while True:
                # --- ⏱️ BẮT ĐẦU ĐO TỔNG THỜI GIAN ---
                total_start = time.time()

                # 1. Đọc Mic
                data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                
                rolling_buffer.append(np.frombuffer(data, dtype=np.int16))
                if len(rolling_buffer) < 10: continue
                
                full_clip = np.concatenate(rolling_buffer)
                input_tensor = torch.from_numpy(full_clip[-self.TARGET_LENGTH:].astype(np.float32) / 32768.0).to(self.device)
                
                if input_tensor.size(0) < 16000: continue
                
                # --- ⏱️ BẮT ĐẦU ĐO INFERENCE (Chỉ AI) ---
                inf_start = time.time()

                with torch.no_grad():
                    mfcc, mel = self._preprocess(input_tensor)
                    logits = self.model(mfcc, mel)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                
                # --- ⏱️ KẾT THÚC CÁC ĐỒNG HỒ ---
                now = time.time()
                inference_ms = (now - inf_start) * 1000      # Thời gian xử lý AI
                total_ms = (now - total_start) * 1000        # Tổng thời gian hệ thống

                prob_history.append(probs)
                avg_probs = np.mean(prob_history, axis=0)
                p_noise, p_center, p_start, p_end = avg_probs

                # LOGGING
                if p_center > 0.1 or is_triggered:
                    log_str = "🔍 "
                    for idx, p in enumerate(avg_probs): 
                        bar = "█" * int(p * 5)
                        log_str += f"{CLASS_NAMES[idx]}: {bar:<5} {int(p*100):2d}% | "
                    
                    # In ra Latency để kiểm tra
                    # Nếu thấy Inference MS tầm 20-30ms là NGON
                    logger.info(f"{log_str} ⏱️ AI: {inference_ms:.1f}ms")

                # TRIGGER LOGIC
                if not is_triggered:
                    if p_center >= 0.80:
                        logger.info(f"\n⚡ PHÁT HIỆN TỪ KHÓA! (Conf: {p_center:.1%}) - Latency: {inference_ms:.1f}ms")
                        is_triggered = True
                        post_trigger_count = 0
                else:
                    post_trigger_count += 1
                    if post_trigger_count >= 3: 
                        logger.info("✅ XÁC NHẬN LỆNH.")
                        self._play_sound() 
                        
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
    # Nhớ đổi tên file nếu file của mày tên khác
    engine = CustomWakeWord(model_path="amazon_int8.pt") 
    engine.run()