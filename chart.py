import os
import torch
import torch.nn as nn
import torchaudio.transforms as T
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.io import wavfile
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, classification_report
from tqdm import tqdm

# ================= CẤU HÌNH (SỬA LẠI ĐƯỜNG DẪN CỦA BẠN) =================
MODEL_PATH = "amazon_2class_best.pth"

# 👇 Thay đường dẫn folder chứa file wav của bạn vào đây
WAKE_DIR = r"D:\CODEs\DATN\new-traning\datasets\wake" 
OTHER_DIR = r"D:\CODEs\DATN\new-traning\datasets\other" # Hoặc folder noise bất kỳ

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
THRESHOLD = 0.85 # Ngưỡng giống lúc stream

# ================= KIẾN TRÚC MODEL (KHỚP 100%) =================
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

# ================= HÀM XỬ LÝ =================
def load_and_predict(filepath, model, mfcc_t, mel_t):
    try:
        sr, audio_np = wavfile.read(filepath)
        # Chuẩn hóa độ dài 16000
        if len(audio_np) < 16000:
            pad = 16000 - len(audio_np)
            audio_np = np.pad(audio_np, (0, pad), 'constant')
        else:
            audio_np = audio_np[:16000]
            
        # Convert sang Tensor
        if audio_np.dtype == np.int16:
            audio = torch.from_numpy(audio_np.astype(np.float32)/32768.0)
        else:
            audio = torch.from_numpy(audio_np.astype(np.float32))
            
        audio = audio.unsqueeze(0).to(DEVICE)

        # Feature extraction
        mfcc = mfcc_t(audio)
        mel = mel_t(audio)
        
        # Norm (QUAN TRỌNG)
        mfcc = (mfcc - mfcc.mean(dim=(1,2), keepdim=True)) / (mfcc.std(dim=(1,2), keepdim=True) + 1e-9)
        mel = (mel - mel.mean(dim=(1,2), keepdim=True)) / (mel.std(dim=(1,2), keepdim=True) + 1e-9)

        with torch.no_grad():
            logits = model(mfcc, mel)
            probs = torch.softmax(logits, dim=1)
            # Trả về xác suất Class 1 (Wake Word)
            return probs[0, 1].item()
    except Exception as e:
        return None

def make_graphs():
    print(f"🔄 Đang load model: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("❌ Không tìm thấy file model!")
        return

    model = AmazonGatedModel(num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(DEVICE)
    mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(DEVICE)

    y_true = []   # Nhãn thực tế (0 hoặc 1)
    y_scores = [] # Xác suất dự đoán (0.0 -> 1.0)

    # --- QUÉT FOLDER WAKE WORD (Class 1) ---
    print(f"📂 Đang quét Wake Word...")
    files_wake = [os.path.join(WAKE_DIR, f) for f in os.listdir(WAKE_DIR) if f.endswith('.wav')]
    # files_wake = files_wake[:500] # Bỏ comment nếu muốn chạy thử nhanh 500 file
    for f in tqdm(files_wake):
        score = load_and_predict(f, model, mfcc_t, mel_t)
        if score is not None:
            y_true.append(1)
            y_scores.append(score)

    # --- QUÉT FOLDER NOISE/OTHER (Class 0) ---
    print(f"📂 Đang quét Noise...")
    files_other = [os.path.join(OTHER_DIR, f) for f in os.listdir(OTHER_DIR) if f.endswith('.wav')]
    # files_other = files_other[:500] # Bỏ comment nếu muốn chạy thử nhanh 500 file
    for f in tqdm(files_other):
        score = load_and_predict(f, model, mfcc_t, mel_t)
        if score is not None:
            y_true.append(0)
            y_scores.append(score)

    # --- TÍNH TOÁN ---
    # Chuyển xác suất thành nhãn 0/1 dựa trên Threshold
    y_pred = [1 if s >= THRESHOLD else 0 for s in y_scores]
    
    acc = accuracy_score(y_true, y_pred)
    print(f"\n📊 Accuracy tổng: {acc*100:.2f}%")
    print(classification_report(y_true, y_pred, target_names=['Noise', 'Wake Word']))

    # --- VẼ BIỂU ĐỒ ---
    plt.figure(figsize=(14, 6))

    # 1. Confusion Matrix
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Noise', 'Wake Word'], 
                yticklabels=['Noise', 'Wake Word'])
    plt.title(f'Confusion Matrix (Threshold={THRESHOLD})')
    plt.ylabel('Thực tế (True Label)')
    plt.xlabel('Dự đoán (Predicted Label)')

    # 2. ROC Curve
    plt.subplot(1, 2, 2)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Báo ảo)')
    plt.ylabel('True Positive Rate (Độ nhạy)')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")

    # Lưu và hiện
    save_path = 'ket_qua_danh_gia.png'
    plt.savefig(save_path)
    print(f"\n✅ Đã lưu biểu đồ đánh giá vào: {save_path}")
    plt.show()

if __name__ == "__main__":
    make_graphs()