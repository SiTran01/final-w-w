import torch
import torch.nn as nn
import torchaudio.transforms as T
import numpy as np
import pyaudio
import os
import time
import msvcrt
from pathlib import Path as PathLib

# ============================================================================
# Model Definitions (GIỮ NGUYÊN)
# ============================================================================

class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1); self.bn1 = nn.BatchNorm2d(32); self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1); self.bn2 = nn.BatchNorm2d(64); self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1); self.bn3 = nn.BatchNorm2d(128); self.pool3 = nn.MaxPool2d(2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        return self.adaptive_pool(x).view(x.size(0), -1)

class LSTMBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 64, 2, batch_first=True, bidirectional=True)
    def forward(self, x):
        x = x.transpose(1, 2)
        _, (h, _) = self.lstm(x)
        return torch.cat([h[-2], h[-1]], dim=1)

class GatedFusionLSTMCNN(nn.Module):
    def __init__(self, num_classes=4, use_regression=False):
        super().__init__()
        self.lstm_backbone = LSTMBackbone()
        self.cnn_backbone = CNNBackbone()
        self.use_regression = use_regression
        self.fc = nn.Linear(128 + 128, num_classes)
        self.gate_lstm = nn.Linear(128, 128)
        self.gate_cnn = nn.Linear(128, 128)
        self.dropout = nn.Dropout(0.5)
        if use_regression:
            self.regression_head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, mfcc, mel):
        l = self.lstm_backbone(mfcc)
        c = self.cnn_backbone(mel)
        g_l = torch.sigmoid(self.gate_lstm(l))
        g_c = torch.sigmoid(self.gate_cnn(c))
        fused = torch.cat([l * g_l, c * g_c], dim=1)
        logits = self.fc(self.dropout(fused))
        if self.use_regression:
            return logits, self.regression_head(fused)
        return logits

# ============================================================================
# Setup Processing
# ============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

SAMPLE_RATE = 16000
TARGET_LENGTH = 16000

mfcc_transform = T.MFCC(sample_rate=SAMPLE_RATE, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(device)
mel_transform = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=64).to(device)

def process_audio(audio_data):
    # Hàm này giờ chỉ nhận đúng 16000 mẫu (đã cắt sẵn)
    if audio_data.dtype == np.int16: audio_data = audio_data.astype(np.float32) / 32768.0
    waveform = torch.from_numpy(audio_data).unsqueeze(0).to(device)
    
    # Đảm bảo đúng độ dài (phòng hờ)
    if waveform.size(1) < TARGET_LENGTH:
        waveform = torch.nn.functional.pad(waveform, (0, TARGET_LENGTH - waveform.size(1)))
    else:
        waveform = waveform[:, :TARGET_LENGTH]
        
    mfcc = (mfcc_transform(waveform) - mfcc_transform(waveform).mean()) / (mfcc_transform(waveform).std() + 1e-10)
    mel = (mel_transform(waveform) - mel_transform(waveform).mean()) / (mel_transform(waveform).std() + 1e-10)
    return mfcc, mel

# ============================================================================
# Load Model
# ============================================================================
model_path = "method2_model.pth"
if not os.path.exists(model_path):
    # Tìm xung quanh
    for p in ["../method2_model.pth", "models/method2_model.pth", "best_model.pth"]:
        if os.path.exists(p): model_path = p; break

print(f"Loading model: {model_path}")

try:
    if "method2" in model_path or "4class" in model_path:
        model = GatedFusionLSTMCNN(num_classes=4, use_regression=False)
        is_method2 = True
        labels_map = {0: "NEGATIVE", 1: "CENTER (Wake)", 2: "START", 3: "END"}
        print(">> Mode: Multi-aligned Output (4 Classes)")
    else:
        # Fallback cho model cũ
        model = GatedFusionLSTMCNN(num_classes=2, use_regression=True)
        is_method2 = False
        labels_map = {0: "WAKE", 1: "OTHER"}
        print(">> Mode: Binary + Regression")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    print(">> Model loaded successfully!")

except Exception as e:
    print(f"ERROR: {e}")
    exit()

# ============================================================================
# Main Loop (PHIÊN BẢN SLIDING WINDOW)
# ============================================================================
CHUNK = 1024
RATE = 16000
RECORD_SECONDS = 2.5 # Tăng lên 2.5s để có không gian trượt
WINDOW_STEP = 1600   # Trượt mỗi 0.1s (100ms)

p = pyaudio.PyAudio()
stream = p.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)

print("\n" + "="*60)
print(" MANUAL TEST TOOL - SLIDING WINDOW SCANNER")
print("="*60)
print(" [Q] -> Record 2.5s & Scan for Wake Word")
print(" [ESC] -> Quit")
print("-" * 60)

while True:
    if msvcrt.kbhit():
        key = msvcrt.getch()
        if key == b'\x1b': break
        if key.lower() == b'q':
            print("\n🔴 Recording 2.5s...", end="", flush=True)
            frames = []
            for _ in range(int(RATE / CHUNK * RECORD_SECONDS)):
                frames.append(stream.read(CHUNK))
            print(" Done. Scanning...")
            
            # Gộp thành 1 mảng lớn
            full_audio = np.frombuffer(b''.join(frames), dtype=np.int16)
            
            # --- LOGIC QUÉT TRƯỢT (SLIDING WINDOW) ---
            best_center_conf = 0.0
            best_result = None
            best_time = 0.0
            
            # Tính số bước nhảy
            total_samples = len(full_audio)
            num_steps = (total_samples - TARGET_LENGTH) // WINDOW_STEP
            
            print(f"Scanning {num_steps} windows...")
            
            for i in range(num_steps):
                # Cắt cửa sổ 1 giây (16000 mẫu)
                start = i * WINDOW_STEP
                end = start + TARGET_LENGTH
                window_audio = full_audio[start:end]
                
                # Predict
                mfcc, mel = process_audio(window_audio)
                with torch.no_grad():
                    output = model(mfcc, mel)
                    
                    if is_method2:
                        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                        center_conf = probs[1] # Xác suất lớp CENTER
                        
                        # Lưu lại kết quả tốt nhất (khi Center cao nhất)
                        if center_conf > best_center_conf:
                            best_center_conf = center_conf
                            best_result = probs
                            best_time = start / RATE
                    else:
                        # Logic cũ (bỏ qua cho gọn)
                        pass
            
            # --- HIỂN THỊ KẾT QUẢ TỐT NHẤT ---
            print("-" * 30)
            if best_result is not None:
                # Tìm ra lớp chiến thắng trong cửa sổ tốt nhất
                pred = np.argmax(best_result)
                
                print(f"🏆 BEST MATCH found at {best_time:.2f}s")
                
                # Vẽ biểu đồ
                for i in range(4):
                    prob = best_result[i]
                    bar_len = int(prob * 20)
                    bar = "█" * bar_len + "░" * (20 - bar_len)
                    marker = ["NOISE ", "CENTER", "START ", "END   "][i]
                    prefix = ">> " if i == pred else "   "
                    print(f"{prefix}{marker} : [{bar}] {prob:.1%}")
                
                if best_center_conf > 0.8:
                    print(f"\n✅ WAKE WORD DETECTED! (Conf: {best_center_conf:.1%})")
                elif best_center_conf > 0.5:
                     print(f"\n⚠️  Weak Detection (Conf: {best_center_conf:.1%})")
                else:
                    print(f"\n❌ No Wake Word found.")
            else:
                print("❌ Error during scan.")

            print("\nPress 'Q' to try again...")

stream.stop_stream()
stream.close()
p.terminate()