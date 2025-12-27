import os
import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T
import pyaudio
import sys
from collections import deque

# --- GIỮ NGUYÊN CÁC CLASS MODEL ĐỂ KHÔNG LỖI LOAD FILE .PTH ---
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

class AmazonGatedModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.lstm_backbone = LSTMBackbone(); self.cnn_backbone = CNNBackbone()
        self.gate_cnn = nn.Linear(128, 128); self.gate_lstm = nn.Linear(128, 128)
        self.fc = nn.Linear(256, num_classes); self.dropout = nn.Dropout(0.3)
    def forward(self, mfcc, mel):
        c, l = self.cnn_backbone(mel), self.lstm_backbone(mfcc)
        g_c, g_l = torch.sigmoid(self.gate_cnn(c)), torch.sigmoid(self.gate_lstm(l))
        fused = torch.cat([c * g_c, l * g_l], dim=1)
        return self.fc(self.dropout(fused))

class CustomWakeWord:
    def __init__(self, model_path="amazon_best_model.pth"):
        self.CHUNK = 800  # Trượt mỗi 50ms
        self.SAMPLE_RATE = 16000
        self.TARGET_LENGTH = 16000 
        self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = AmazonGatedModel(num_classes=4).to(self.DEVICE)
        self.model.load_state_dict(torch.load(model_path, map_location=self.DEVICE))
        self.model.eval()

        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(self.DEVICE)
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(self.DEVICE)

    def wait_for_wake(self, **kwargs):
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=self.SAMPLE_RATE, input=True, frames_per_buffer=self.CHUNK)
        
        audio_storage = np.zeros(self.TARGET_LENGTH, dtype=np.float32)
        prob_history = deque(maxlen=3) 

        print("\n" + "—"*75)
        print(f"{'NHÃN':<7} | {'BIỂU ĐỒ PHÂN TÍCH (AMAZON MULTI-ALIGN)':<35} | {'XÁC SUẤT'}")
        print("—"*75)

        try:
            while True:
                data = stream.read(self.CHUNK, exception_on_overflow=False)
                # Nhân thêm Gain (x5.0) để tăng độ nhạy thực tế
                audio_chunk = (np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0) * 5.0
                
                audio_storage = np.roll(audio_storage, -self.CHUNK)
                audio_storage[-self.CHUNK:] = audio_chunk

                t = torch.from_numpy(audio_storage).unsqueeze(0).to(self.DEVICE)
                t = (t - t.mean()) / (t.std() + 1e-6)

                with torch.no_grad():
                    mfcc = (self.mfcc_t(t) - self.mfcc_t(t).mean()) / (self.mfcc_t(t).std() + 1e-6)
                    mel = (self.mel_t(t) - self.mel_t(t).mean()) / (self.mel_t(t).std() + 1e-6)
                    
                    probs = torch.softmax(self.model(mfcc, mel), dim=1)[0].cpu().numpy()
                    prob_history.append(probs)
                    avg_probs = np.mean(list(prob_history), axis=0)
                    
                    p_other, p_center, p_start, p_end = avg_probs

                    # Hàm vẽ thanh progress bar
                    def make_bar(val, length=10):
                        bar_len = int(val * length)
                        return "█" * bar_len + "░" * (length - bar_len)

                    # Chỉ in log khi không phải là im lặng tuyệt đối
                    if p_other < 0.99:
                        sys.stdout.write(
                            f"\r[START {make_bar(p_start)}] [CENTER {make_bar(p_center)}] [END {make_bar(p_end)}] "
                            f"| C:{p_center:.2f} S:{p_start:.2f} E:{p_end:.2f}"
                        )
                        sys.stdout.flush()

                    # --- LOGIC KÍCH HOẠT (HẠ NGƯỠNG ĐỂ NHẠY NHƯ FILE CŨ) ---
                    if p_center > 0.37:
                        print(f"\n\n✨ [DETECTED] TỪ KHÓA 'SEVEN' ĐƯỢC KÍCH HOẠT! (Độ tin cậy: {p_center*100:.1f}%)")
                        return True

        except KeyboardInterrupt:
            print("\n\n🛑 Đã tắt hệ thống nhận diện.")
            return False
        finally:
            stream.stop_stream(); stream.close(); p.terminate()