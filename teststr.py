import os
import sys
import wave
import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T
from collections import deque

# --- IMPORT Pydub (Hỗ trợ m4a) ---
try:
    from pydub import AudioSegment
except ImportError:
    pass

# ==========================================
# 0. CẤU HÌNH
# ==========================================
TEST_FILE = "streaming_test_audio.wav"
MODEL_PATH = "amazon_best_model.pth"
LOG_FILE = "log.txt"
SILENCE_THRESHOLD = 500 

# ==========================================
# 1. MODEL DEFINITION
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
        self.cnn = CNNBackbone(); self.lstm = LSTMBackbone()
        self.gate_cnn = nn.Linear(128, 128); self.gate_lstm = nn.Linear(128, 128)
        self.fc = nn.Linear(256, num_classes); self.dropout = nn.Dropout(0.3)
    def forward(self, mfcc, mel):
        c, l = self.cnn(mel), self.lstm(mfcc)
        fused = torch.cat([c * torch.sigmoid(self.gate_cnn(c)), l * torch.sigmoid(self.gate_lstm(l))], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# 2. UTILS
# ==========================================
def format_time(seconds):
    """Convert 125.5 -> '02m 05s'"""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}m {s:02d}s"

# ==========================================
# 3. EVALUATION ENGINE
# ==========================================
def run_evaluation():
    if not os.path.exists(TEST_FILE):
        print(f"❌ File not found: {TEST_FILE}"); return

    TARGET_FILE = TEST_FILE
    if TEST_FILE.endswith(".m4a"):
        print("🔄 Converting m4a to wav...")
        try:
            audio = AudioSegment.from_file(TEST_FILE)
            audio = audio.set_frame_rate(16000).set_channels(1)
            audio.export("temp.wav", format="wav")
            TARGET_FILE = "temp.wav"
        except:
            print("❌ Cần cài ffmpeg & pydub"); return

    device = torch.device('cpu')
    model = AmazonGatedModel(num_classes=4).to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except:
        print("❌ Model Error"); return
    model.eval()
    
    mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(device)
    mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(device)

    def preprocess_input(audio_tensor):
        mfcc = mfcc_t(audio_tensor)
        mel = mel_t(audio_tensor)
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-9)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)
        return mfcc.unsqueeze(0), mel.unsqueeze(0)

    wf = wave.open(TARGET_FILE, 'rb')
    file_rate = wf.getframerate()
    total_frames = wf.getnframes()
    
    with open(LOG_FILE, "w", encoding="utf-8") as f_log:
        def log_to_both(message, color_code=None):
            f_log.write(message + "\n")
            f_log.flush()
            if color_code:
                print(f"{color_code}{message}\033[0m")
            else:
                print(message)

        log_to_both(f"\n🎧 Đang xử lý: {TEST_FILE} (Rate: {file_rate}Hz)")
        log_to_both("-" * 80)
        log_to_both(f"{'TIME':<12} | {'TYPE':<15} | {'CONF':<10} | {'VOLUME':<8} | {'DETAIL'}")
        log_to_both("-" * 80)

        CHUNK_SIZE = int(file_rate * 0.1) 
        buffer_16k = deque(maxlen=15)
        prob_history = deque(maxlen=3)
        detections = []
        frame_idx = 0
        cooldown = 0
        last_print_time = -1

        while frame_idx < total_frames:
            data = wf.readframes(CHUNK_SIZE)
            if len(data) == 0: break
            
            native_numpy = np.frombuffer(data, dtype=np.int16)
            volume = np.abs(native_numpy).mean()
            
            # Resampling
            if file_rate == 48000: resampled_numpy = native_numpy[::3]
            elif file_rate == 44100: 
                indices = np.linspace(0, len(native_numpy)-1, int(len(native_numpy) * 16000/44100)).astype(int)
                resampled_numpy = native_numpy[indices]
            else: resampled_numpy = native_numpy 

            chunk_16k = torch.from_numpy(resampled_numpy.astype(np.float32) / 32768.0).to(device)
            buffer_16k.append(chunk_16k)
            frame_idx += CHUNK_SIZE
            
            if len(buffer_16k) < 10: continue

            full_clip = torch.cat(list(buffer_16k))
            if full_clip.size(0) > 16000: input_tensor = full_clip[-16000:]
            else: continue

            with torch.no_grad():
                mfcc, mel = preprocess_input(input_tensor)
                logits = model(mfcc, mel)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

            p_noise = probs[0]
            p_wake = probs[1] + probs[2] + probs[3]
            prob_history.append(p_wake)
            avg_wake = np.mean(prob_history)
            
            current_second = frame_idx / file_rate
            time_str = format_time(current_second)

            # --- LOGIC IN TRẠNG THÁI ---
            if current_second - last_print_time >= 0.5:
                last_print_time = current_second
                if avg_wake < 0.85:
                    if volume < SILENCE_THRESHOLD:
                        log_type, detail = "🔇 SILENCE", "Im lặng"
                    else:
                        log_type, detail = "🔊 NOISE/OTHER", "Tiếng ồn/Nói khác"
                    
                    line = f"[{time_str}] | {log_type:<15} | {p_noise:.1%} (N) | {int(volume):<8} | {detail}"
                    log_to_both(line)

            # --- TRIGGER LOGIC ---
            if cooldown > 0:
                cooldown -= 1
            elif avg_wake >= 0.90:
                line = f"[{time_str}] | ⚡ DETECTED!    | {avg_wake:.1%}     | {int(volume):<8} | BẮT ĐƯỢC LỆNH!"
                log_to_both(line, color_code="\033[92m")
                detections.append(time_str) # Lưu định dạng phút giây vào tổng kết
                cooldown = 15 
                buffer_16k.clear()
                prob_history.clear()

        log_to_both("\n" + "="*50)
        log_to_both(f"🎯 TỔNG KẾT: Phát hiện {len(detections)} lần.")
        log_to_both(f"📍 Tại các mốc: {detections}")
        log_to_both("="*50)

    wf.close()
    if os.path.exists("temp.wav"): os.remove("temp.wav")

if __name__ == "__main__":
    run_evaluation()