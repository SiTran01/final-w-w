import os
import torch
import torch.nn as nn
import torchaudio.transforms as T
from scipy.io import wavfile
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# 1. CẤU HÌNH
# ==========================================
MODEL_PATH = "amazon_2class_best.pth" 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Đường dẫn folder test
# Nếu không có hoặc để trống (""), code sẽ tự động bỏ qua
WAKE_DIR = r"" 
OTHER_DIR = r"D:\CODEs\DATN\speech_commands_v0.02\stop"

THRESHOLD = 0.85 
STRIDE = 1600    

# ==========================================
# 2. KIẾN TRÚC MODEL (GIỮ NGUYÊN)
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
# 3. ENGINE BENCHMARK
# ==========================================
class Reporter:
    def __init__(self, model_path):
        self.model = AmazonGatedModel(num_classes=2).to(DEVICE)
        try:
            # Load weights
            self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            print(f"✅ Loaded Model: {model_path}")
        except Exception as e:
            print(f"❌ Lỗi load model (Code vẫn sẽ chạy nhưng kết quả sai): {e}")
        
        self.model.eval()
        
        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(DEVICE)
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(DEVICE)

    def process_batch(self, audio_tensor):
        mfcc = self.mfcc_t(audio_tensor)
        mel = self.mel_t(audio_tensor)
        # Instance Norm
        mfcc = (mfcc - mfcc.mean(dim=(1,2), keepdim=True)) / (mfcc.std(dim=(1,2), keepdim=True) + 1e-9)
        mel = (mel - mel.mean(dim=(1,2), keepdim=True)) / (mel.std(dim=(1,2), keepdim=True) + 1e-9)
        return mfcc, mel

    def scan_file(self, filepath):
        try:
            sr, audio_np = wavfile.read(filepath)
            # Convert audio
            if audio_np.dtype == np.int16:
                audio = torch.from_numpy(audio_np.astype(np.float32) / 32768.0)
            else:
                audio = torch.from_numpy(audio_np.astype(np.float32))

            # Padding nếu quá ngắn
            if audio.shape[0] < 16000:
                pad = 16000 - audio.shape[0]
                audio = torch.nn.functional.pad(audio, (pad//2, pad - pad//2))
                windows = [audio]
            else:
                windows = []
                for i in range(0, len(audio) - 16000 + 1, STRIDE):
                    windows.append(audio[i : i + 16000])
                if not windows: return 0.0

            batch = torch.stack(windows).to(DEVICE)
            chunk_size = 64
            max_conf = 0.0
            
            with torch.no_grad():
                for i in range(0, len(batch), chunk_size):
                    sub_batch = batch[i:i+chunk_size]
                    mfcc, mel = self.process_batch(sub_batch)
                    logits = self.model(mfcc, mel)
                    probs = torch.softmax(logits, dim=1)
                    
                    curr = probs[:, 1].max().item()
                    if curr > max_conf:
                        max_conf = curr
            return max_conf

        except Exception as e:
            # print(f"Error reading {filepath}: {e}")
            return 0.0

# ==========================================
# 4. CHẠY BÁO CÁO (ĐÃ SỬA)
# ==========================================
def make_report():
    print(f"🚀 BENCHMARK MODEL 2 CLASS")
    print(f"   Threshold: {THRESHOLD}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Không tìm thấy file model: {MODEL_PATH}")
        return

    reporter = Reporter(MODEL_PATH)
    y_true, y_pred = [], []
    
    # --- 1. XỬ LÝ WAKE DIR ---
    if WAKE_DIR and os.path.exists(WAKE_DIR):
        print(f"📂 Scanning Wake Word tại: {WAKE_DIR}")
        wake_files = [os.path.join(WAKE_DIR, f) for f in os.listdir(WAKE_DIR) if f.endswith('.wav')]
        if len(wake_files) == 0:
            print("   ⚠️ Thư mục Wake rỗng, không có file .wav")
        else:
            for f in tqdm(wake_files):
                conf = reporter.scan_file(f)
                y_true.append(1)
                y_pred.append(1 if conf >= THRESHOLD else 0)
    else:
        print(f"⚠️ Bỏ qua WAKE_DIR (Thư mục không tồn tại hoặc để trống)")

    # --- 2. XỬ LÝ OTHER DIR ---
    if OTHER_DIR and os.path.exists(OTHER_DIR):
        print(f"📂 Scanning Other/Noise tại: {OTHER_DIR}")
        other_files = [os.path.join(OTHER_DIR, f) for f in os.listdir(OTHER_DIR) if f.endswith('.wav')]
        if len(other_files) == 0:
            print("   ⚠️ Thư mục Other rỗng, không có file .wav")
        else:
            for f in tqdm(other_files):
                conf = reporter.scan_file(f)
                y_true.append(0)
                y_pred.append(1 if conf >= THRESHOLD else 0)
    else:
        print(f"⚠️ Bỏ qua OTHER_DIR (Thư mục không tồn tại hoặc để trống)")

    # --- 3. TÍNH TOÁN KẾT QUẢ ---
    if len(y_true) == 0:
        print("\n❌ Không có dữ liệu nào được quét! Vui lòng kiểm tra lại đường dẫn.")
        return

    print("\n" + "="*60)
    print("📋 KẾT QUẢ MODEL 2 CLASS")
    print("="*60)
    
    # Handle trường hợp chỉ có 1 class (ví dụ chỉ quét Noise mà không có Wake)
    unique_labels = sorted(list(set(y_true) | set(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    far = fp / (tn + fp) if (tn + fp) > 0 else 0
    acc = accuracy_score(y_true, y_pred)
    
    print(f"✅ Recall (Độ nhạy): {recall*100:.2f}% (Trên tổng {tp+fn} mẫu Wake)")
    print(f"❌ FAR (Báo ảo):     {far*100:.2f}% (Trên tổng {tn+fp} mẫu Noise)")
    print(f"🎯 Accuracy:        {acc*100:.2f}%")
    print("-" * 60)
    print(f"TN: {tn} | FP: {fp} (Báo sai)")
    print(f"FN: {fn} | TP: {tp}")

if __name__ == "__main__":
    make_report()