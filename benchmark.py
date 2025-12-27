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
MODEL_PATH = "amazon_best_model.pth"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Đường dẫn folder test
WAKE_DIR = r"D:\CODEs\DATN\new-traning\datasets\wake"
OTHER_DIR = r"D:\CODEs\DATN\new-traning\datasets\other"

# Chỉ cần Center vượt ngưỡng này là tính DETECTED
THRESHOLD = 0.85 
STRIDE = 1600 # Bước trượt 0.1s

# ==========================================
# 2. MODEL DEFINITION (GIỮ NGUYÊN)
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
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)
    def forward(self, mfcc, mel):
        c, l = self.cnn(mel), self.lstm(mfcc)
        fused = torch.cat([c * torch.sigmoid(self.gate_cnn(c)), l * torch.sigmoid(self.gate_lstm(l))], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# 3. ENGINE BENCHMARK (CÓ INSTANCE NORM)
# ==========================================
class Reporter:
    def __init__(self, model_path):
        self.model = AmazonGatedModel(num_classes=4).to(DEVICE)
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        except:
            print("❌ Lỗi load model. Kiểm tra lại đường dẫn!")
            exit()
        self.model.eval()
        
        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(DEVICE)
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(DEVICE)

    def process_batch(self, audio_tensor):
        """
        Xử lý MFCC/Mel và áp dụng INSTANCE NORMALIZATION
        """
        mfcc = self.mfcc_t(audio_tensor)
        mel = self.mel_t(audio_tensor)
        
        # ==================================================================
        # 🔴 ĐÂY LÀ ĐOẠN MÀY CẦN: INSTANCE NORMALIZATION
        # (x - mean) / std -> Giúp model chống nhiễu và đồng bộ volume
        # ==================================================================
        
        # Tính mean/std cho từng mẫu trong batch (dim 1,2)
        # Cộng 1e-9 để tránh chia cho 0
        mfcc = (mfcc - mfcc.mean(dim=(1,2), keepdim=True)) / (mfcc.std(dim=(1,2), keepdim=True) + 1e-9)
        mel = (mel - mel.mean(dim=(1,2), keepdim=True)) / (mel.std(dim=(1,2), keepdim=True) + 1e-9)
        
        # ==================================================================
        
        return mfcc, mel

    def scan_file(self, filepath):
        """
        Trả về độ tự tin lớn nhất của nhãn CENTER trong file
        """
        try:
            sr, audio_np = wavfile.read(filepath)
            if audio_np.dtype == np.int16:
                audio = torch.from_numpy(audio_np.astype(np.float32) / 32768.0)
            else:
                audio = torch.from_numpy(audio_np.astype(np.float32))

            # Pad nếu file ngắn
            if audio.shape[0] < 16000:
                pad = 16000 - audio.shape[0]
                audio = torch.nn.functional.pad(audio, (pad//2, pad - pad//2))
                windows = [audio]
            else:
                # Cắt cửa sổ trượt
                windows = []
                for i in range(0, len(audio) - 16000 + 1, STRIDE):
                    windows.append(audio[i : i + 16000])
                if not windows: return 0.0

            # Gom thành Batch để xử lý nhanh
            batch = torch.stack(windows).to(DEVICE)
            
            # Chia nhỏ batch để tránh tràn RAM GPU
            chunk_size = 64
            max_conf = 0.0
            
            with torch.no_grad():
                for i in range(0, len(batch), chunk_size):
                    sub_batch = batch[i:i+chunk_size]
                    
                    # Gọi hàm xử lý (đã có Norm)
                    mfcc, mel = self.process_batch(sub_batch)
                    
                    logits = self.model(mfcc, mel)
                    probs = torch.softmax(logits, dim=1)
                    
                    # Lấy max confidence của Center (Class 1)
                    curr = probs[:, 1].max().item()
                    if curr > max_conf:
                        max_conf = curr
            
            return max_conf

        except Exception as e:
            return 0.0

# ==========================================
# 4. CHẠY BÁO CÁO
# ==========================================
def make_report():
    print(f"🚀 BẮT ĐẦU ĐÁNH GIÁ (Instance Norm ON | Threshold={THRESHOLD})...")
    
    reporter = Reporter(MODEL_PATH)
    y_true = []
    y_pred = []
    
    # 1. Quét tập WAKE
    print(f"📂 Scanning Wake Word: {WAKE_DIR}")
    wake_files = [os.path.join(WAKE_DIR, f) for f in os.listdir(WAKE_DIR) if f.endswith('.wav')]
    for f in tqdm(wake_files):
        conf = reporter.scan_file(f)
        y_true.append(1)
        # Chỉ cần CENTER > Threshold là tính
        y_pred.append(1 if conf >= THRESHOLD else 0)
        
    # 2. Quét tập OTHER
    print(f"📂 Scanning Noise/Other: {OTHER_DIR}")
    other_files = [os.path.join(OTHER_DIR, f) for f in os.listdir(OTHER_DIR) if f.endswith('.wav')]
    for f in tqdm(other_files):
        conf = reporter.scan_file(f)
        y_true.append(0)
        y_pred.append(1 if conf >= THRESHOLD else 0)

    # 3. Kết quả
    print("\n" + "="*60)
    print("📋 BẢNG KẾT QUẢ (Đã áp dụng Instance Normalization)")
    print("="*60)
    
    print(classification_report(y_true, y_pred, target_names=['Noise', 'Wake Word'], digits=4))
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print("-" * 60)
    print(f"✅ Recall (Bắt đúng): {tp/(tp+fn)*100:.2f}%")
    print(f"❌ FAR (Báo ảo):     {fp/(tn+fp)*100:.2f}%")
    print(f"🎯 Accuracy:        {accuracy_score(y_true, y_pred)*100:.2f}%")
    print("-" * 60)
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

if __name__ == "__main__":
    make_report()