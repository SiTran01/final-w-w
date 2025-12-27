import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.quantization
import torchaudio.transforms as T
from scipy.io import wavfile
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings

# Tắt warning để đỡ rối mắt
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CẤU HÌNH
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')
MODEL_PATH = "amazon_full_int8.pth"  # File model 366KB

# ==========================================
# 2. ĐỊNH NGHĨA MODEL (PHẢI GIỐNG FILE EXPORT)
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
    def forward(self, x): return self.conv(x).view(x.size(0), -1)
    
    def fuse_model(self):
        for m in self.modules():
            if type(m) == nn.Sequential:
                torch.quantization.fuse_modules(m, ['0', '1', '2'], inplace=True)
                torch.quantization.fuse_modules(m, ['4', '5', '6'], inplace=True)
                torch.quantization.fuse_modules(m, ['8', '9', '10'], inplace=True)

class LSTMBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 64, 2, batch_first=True, bidirectional=True)
    def forward(self, x):
        x = x.transpose(1, 2)
        # Lưu ý: Đã bỏ flatten_parameters để tránh lỗi Quantization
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
        c = self.cnn(mel.unsqueeze(1))
        l = self.lstm(mfcc)
        gate_c = torch.sigmoid(self.gate_cnn(c))
        gate_l = torch.sigmoid(self.gate_lstm(l))
        fused = torch.cat([c * gate_c, l * gate_l], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# 3. HÀM LOAD MODEL STATIC (KHÁC DYNAMIC)
# ==========================================
def load_dynamic_quantized_model():
    device = torch.device('cpu')
    model_fp32 = AmazonGatedModel(num_classes=4).to(device)
    # Quantization động cho LSTM và Linear
    model = torch.quantization.quantize_dynamic(
        model_fp32,
        {nn.LSTM, nn.Linear},
        dtype=torch.qint8
    )
    print(f"⏳ Đang load weight từ {MODEL_PATH}...")
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
        print("✅ Load model thành công!")
    except Exception as e:
        print(f"❌ Lỗi load model: {e}")
        return None
    return model

# ==========================================
# 4. CHẠY TEST
# ==========================================
def get_test_files(folder):
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.wav')]
    spk_map = {}
    for f in files:
        spk_id = os.path.basename(f).split('_')[0]
        if spk_id not in spk_map: spk_map[spk_id] = []
        spk_map[spk_id].append(f)
    spks = list(spk_map.keys()); spks.sort()
    random.seed(SEED); random.shuffle(spks)
    te_ids = spks[int(len(spks)*0.85):]
    return [f for i in te_ids for f in spk_map[i]]

def run_evaluation():
    if not os.path.exists(MODEL_PATH):
        print("❌ Chưa có file model!"); return

    # Load Model Dynamic Quantized
    model = load_dynamic_quantized_model()
    if model is None: return

    # Transforms (Giữ nguyên)
    device = torch.device('cpu')
    mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(device)
    mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(device)

    print("⏳ Đang lấy dữ liệu Test...")
    wake_files = get_test_files(WAKE_DIR)
    other_files = get_test_files(OTHER_DIR)
    print(f"✅ Test Set: {len(wake_files)} Wake | {len(other_files)} Noise")

    y_true = []
    y_scores = []

    # Hàm Predict
    def get_prob(path):
        try:
            sr, audio = wavfile.read(path)
            if audio.dtype == np.int16: audio = audio.astype(np.float32) / 32768.0
            audio = torch.from_numpy(audio).unsqueeze(0)
            if audio.size(1) > 16000: audio = audio[:, :16000]
            else: audio = F.pad(audio, (0, 16000 - audio.size(1)))
            mfcc = mfcc_t(audio)
            mel = mel_t(audio)
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
            mel = (mel - mel.mean()) / (mel.std() + 1e-6)
            with torch.no_grad():
                logits = model(mfcc, mel)
                probs = torch.softmax(logits, dim=1)
                return probs[0, 1].item() + probs[0, 2].item() + probs[0, 3].item()
        except:
            return 0.0

    print("🚀 Đang chạy đánh giá...")

    # --- DEBUG CHECK (QUAN TRỌNG) ---
    print("\n🔍 DEBUG: Kiểm tra 5 mẫu đầu tiên xem model có bị 'chết' không:")
    for i in range(5):
        sample = wake_files[i] if i < len(wake_files) else other_files[0]
        score = get_prob(sample)
        print(f"   - Mẫu {i}: Score = {score:.4f}")
    print("-" * 30)
    # -------------------------------

    for f in tqdm(other_files, desc="Testing Noise"):
        y_true.append(0); y_scores.append(get_prob(f))

    for f in tqdm(wake_files, desc="Testing Wake"):
        y_true.append(1); y_scores.append(get_prob(f))

    # Tính toán kết quả
    y_pred = [1 if s >= 0.5 else 0 for s in y_scores]
    acc = accuracy_score(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    print("\n" + "="*50)
    print(f"📊 KẾT QUẢ DYNAMIC QUANTIZATION (INT8)")
    print(f"🔹 Accuracy: {acc*100:.2f}%")
    print(f"🔹 AUC:      {roc_auc:.4f}")
    print("="*50)

    # Vẽ hình
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Noise', 'Wake'], yticklabels=['Noise', 'Wake'])
    plt.title('Confusion Matrix')

    plt.subplot(1, 2, 2)
    plt.plot(fpr, tpr, color='red', lw=2, label=f'INT8 AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.legend(loc="lower right")
    plt.title('ROC Curve')

    plt.tight_layout()
    plt.savefig('final_result_full_int8.png')
    print("✅ Đã lưu hình: final_result_full_int8.png")
    plt.show()

if __name__ == "__main__":
    run_evaluation()