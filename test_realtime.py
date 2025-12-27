import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
import soundfile as sf
import numpy as np
from tqdm import tqdm

# ==========================================
# CẤU HÌNH
# ==========================================
MODEL_PATH = r"best_balanced_model.pth"

# Đường dẫn folder (Đảm bảo đúng đường dẫn này)
WAKE_FOLDER = r"D:\CODEs\DATN\new-traning\datasets\wake"   
OTHER_FOLDER = r"D:\CODEs\DATN\new-traning\datasets\other" 

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 🔥 Đặt 0.5 để test độ nhạy thực tế
CONFIDENCE_THRESHOLD = 0.5 

# ==========================================
# MODEL DEFINITION (GIỮ NGUYÊN)
# ==========================================
class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1); self.bn1 = nn.BatchNorm2d(32); self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1); self.bn2 = nn.BatchNorm2d(64); self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1); self.bn3 = nn.BatchNorm2d(128); self.pool3 = nn.MaxPool2d(2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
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
    def __init__(self, num_classes=4):
        super().__init__()
        self.lstm_backbone = LSTMBackbone()
        self.cnn_backbone = CNNBackbone()
        self.gate_lstm = nn.Linear(128, 128)
        self.gate_cnn = nn.Linear(128, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128 + 128, num_classes)

    def forward(self, mfcc, mel):
        l = self.lstm_backbone(mfcc)
        c = self.cnn_backbone(mel)
        g_l = torch.sigmoid(self.gate_lstm(l))
        g_c = torch.sigmoid(self.gate_cnn(c))
        fused = torch.cat([l * g_l, c * g_c], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# HÀM LOAD FILE (ĐÃ SỬA DÙNG OS.WALK)
# ==========================================
def load_files_robust(folder):
    """Tìm tất cả file wav bất chấp cấu trúc thư mục"""
    files = []
    print(f"🔎 Đang quét folder: {folder}")
    if not os.path.exists(folder):
        print(f"❌ Folder không tồn tại: {folder}")
        return []
        
    for root, dirs, filenames in os.walk(folder):
        for filename in filenames:
            # Kiểm tra đuôi file (cả hoa và thường)
            if filename.lower().endswith('.wav'):
                files.append(os.path.join(root, filename))
    
    print(f"   -> Tìm thấy: {len(files)} file")
    return files

# ==========================================
# MAIN LOOP
# ==========================================
def run_benchmark():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ LỖI: Không tìm thấy model {MODEL_PATH}")
        return

    print(f"📥 Loading model...")
    model = GatedFusionLSTMCNN(num_classes=4).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # Quét file bằng hàm mới
    wake_files = load_files_robust(WAKE_FOLDER)
    other_files = load_files_robust(OTHER_FOLDER)

    if len(wake_files) == 0:
        print("❌ Vẫn không tìm thấy file Wake nào! Kiểm tra lại đường dẫn.")
        return

    # Transforms
    mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 512, 'hop_length': 160, 'n_mels': 64}).to(DEVICE)
    mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=512, hop_length=160, n_mels=64).to(DEVICE)

    print(f"\n📊 BẮT ĐẦU TEST (Ngưỡng {CONFIDENCE_THRESHOLD})")
    print("-" * 30)

    # --- RECALL ---
    print(f"[1/2] Checking RECALL ({len(wake_files)} files)...")
    detected = 0
    
    # Dùng list comprehension để tạo batch test nếu cần, nhưng loop cho đơn giản
    for path in tqdm(wake_files):
        try:
            wav, sr = sf.read(path)
            if len(wav.shape) > 1: wav = wav[:, 0]
            wav = wav.astype(np.float32)

            # Pad 0.5s hai đầu
            pad = np.zeros(8000, dtype=np.float32)
            wav_pad = np.concatenate([pad, wav, pad])
            
            max_conf = 0.0
            
            # Quét cửa sổ trượt
            for i in range(0, len(wav_pad) - 16000, 1600): # Step 0.1s
                chunk = wav_pad[i : i+16000]
                if len(chunk) != 16000: continue
                
                t = torch.from_numpy(chunk).unsqueeze(0).to(DEVICE)
                t = (t - t.mean()) / (t.std() + 1e-9) # Norm

                m_feat = mfcc_t(t)
                s_feat = mel_t(t)
                m = (m_feat - m_feat.mean()) / (m_feat.std() + 1e-9)
                s = (s_feat - s_feat.mean()) / (s_feat.std() + 1e-9)
                
                with torch.no_grad():
                    out = model(m, s)
                    probs = torch.softmax(out, dim=1)
                    # Cộng xác suất Wake (Class 1+2+3)
                    prob_wake = probs[0, 1].item() + probs[0, 2].item() + probs[0, 3].item()
                    if prob_wake > max_conf: max_conf = prob_wake
            
            if max_conf > CONFIDENCE_THRESHOLD:
                detected += 1
        except:
            continue

    recall = 100 * detected / len(wake_files)
    print(f"✅ RECALL: {recall:.2f}% ({detected}/{len(wake_files)})")

    # --- FAR ---
    print(f"\n[2/2] Checking FAR ({len(other_files)} files)...")
    false_alarm = 0
    
    for path in tqdm(other_files):
        try:
            wav, sr = sf.read(path)
            if len(wav.shape) > 1: wav = wav[:, 0]
            wav = wav.astype(np.float32)

            pad = np.zeros(8000, dtype=np.float32)
            wav_pad = np.concatenate([pad, wav, pad])
            
            is_wrong = False
            for i in range(0, len(wav_pad) - 16000, 1600):
                chunk = wav_pad[i : i+16000]
                if len(chunk) != 16000: continue
                
                t = torch.from_numpy(chunk).unsqueeze(0).to(DEVICE)
                t = (t - t.mean()) / (t.std() + 1e-9)

                m_feat = mfcc_t(t)
                s_feat = mel_t(t)
                m = (m_feat - m_feat.mean()) / (m_feat.std() + 1e-9)
                s = (s_feat - s_feat.mean()) / (s_feat.std() + 1e-9)
                
                with torch.no_grad():
                    out = model(m, s)
                    probs = torch.softmax(out, dim=1)
                    prob_wake = probs[0, 1].item() + probs[0, 2].item() + probs[0, 3].item()
                    
                    if prob_wake > CONFIDENCE_THRESHOLD:
                        is_wrong = True
                        break
            
            if is_wrong: false_alarm += 1
        except:
            continue

    far = 100 * false_alarm / len(other_files)
    print(f"❌ FAR: {far:.2f}% ({false_alarm}/{len(other_files)})")

    # --- FINAL REPORT ---
    print("\n" + "="*50)
    print(f"📊 REPORT (Ngưỡng {CONFIDENCE_THRESHOLD})")
    print(f"✅ RECALL: {recall:.2f}%")
    print(f"❌ FAR    : {far:.2f}%")
    print("="*50)

if __name__ == "__main__":
    run_benchmark()