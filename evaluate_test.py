import os
import random
import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T
from scipy.io import wavfile
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ==========================================
# 1. CẤU HÌNH (QUAN TRỌNG: SEED PHẢI GIỐNG FILE TRAIN)
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets" # Sửa lại đường dẫn của bạn
MODEL_PATH = "amazon_2class_best.pth"
THRESHOLD = 0.5

WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')

# ==========================================
# 2. HÀM CHIA DATASET (COPY Y HỆT FILE TRAIN)
# ==========================================
def get_speaker_split(folder, label):
    # Lấy danh sách file y hệt lúc train
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.wav')]
    files.sort() # Sort để đảm bảo thứ tự ban đầu luôn giống nhau trước khi shuffle
    
    spk_map = {}
    for f in files:
        spk_id = os.path.basename(f).split('_')[0]
        if spk_id not in spk_map: spk_map[spk_id] = []
        spk_map[spk_id].append(f)
    
    spks = list(spk_map.keys())
    spks.sort() # Sort key trước khi shuffle
    
    # Shuffle với SEED 42 -> Kết quả sẽ luôn giống hệt lúc train
    random.seed(SEED) 
    random.shuffle(spks)
    
    n = len(spks)
    idx_train = int(n * 0.70)
    idx_val = int(n * 0.85)
    
    # Lấy phần Test (15% cuối cùng)
    te_ids = spks[idx_val:]
    
    def to_list(ids): return [f for i in ids for f in spk_map[i]]
    return to_list(te_ids)

# ==========================================
# 3. KIẾN TRÚC MODEL (ĐỂ LOAD WEIGHT)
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
# 4. HÀM DỰ ĐOÁN
# ==========================================
def predict_file(filepath, model, mfcc_t, mel_t):
    try:
        sr, audio_np = wavfile.read(filepath)
        # Pad/Trim 16000
        if len(audio_np) < 16000:
            pad = 16000 - len(audio_np)
            audio_np = np.pad(audio_np, (0, pad), 'constant')
        else:
            audio_np = audio_np[:16000]
            
        if audio_np.dtype == np.int16:
            audio = torch.from_numpy(audio_np.astype(np.float32)/32768.0)
        else:
            audio = torch.from_numpy(audio_np.astype(np.float32))
            
        audio = audio.unsqueeze(0).to(DEVICE)
        
        mfcc = mfcc_t(audio)
        mel = mel_t(audio)
        
        # Norm giống lúc train
        mfcc = (mfcc - mfcc.mean(dim=(1,2), keepdim=True)) / (mfcc.std(dim=(1,2), keepdim=True) + 1e-9)
        mel = (mel - mel.mean(dim=(1,2), keepdim=True)) / (mel.std(dim=(1,2), keepdim=True) + 1e-9)
        
        with torch.no_grad():
            logits = model(mfcc, mel)
            probs = torch.softmax(logits, dim=1)
            return probs[0, 1].item() # Trả về xác suất Wake Word
    except:
        return None

# ==========================================
# 5. MAIN: TÁI TẠO TEST SET VÀ ĐÁNH GIÁ
# ==========================================
def run_evaluation():
    print("🔄 Đang tái tạo lại Test Set (15%) từ Seed 42...")
    
    # 1. Lấy danh sách file Test chuẩn xác
    test_wake_files = get_speaker_split(WAKE_DIR, 1)
    test_other_files = get_speaker_split(OTHER_DIR, 0)
    
    print(f"✅ Đã tìm thấy: {len(test_wake_files)} file Wake Test")
    print(f"✅ Đã tìm thấy: {len(test_other_files)} file Other Test")
    print("-" * 50)
    
    # 2. Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Không tìm thấy model: {MODEL_PATH}")
        return
        
    model = AmazonGatedModel(num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    
    mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(DEVICE)
    mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(DEVICE)
    
    # 3. Chạy đánh giá
    y_true = []
    y_scores = []
    
    print("🚀 Đang chạy model trên tập Test...")
    
    # Quét Wake Test
    for f in tqdm(test_wake_files, desc="Testing Wake"):
        score = predict_file(f, model, mfcc_t, mel_t)
        if score is not None:
            y_true.append(1)
            y_scores.append(score)
            
    # Quét Other Test
    for f in tqdm(test_other_files, desc="Testing Other"):
        score = predict_file(f, model, mfcc_t, mel_t)
        if score is not None:
            y_true.append(0)
            y_scores.append(score)
            
    # 4. Vẽ biểu đồ và Báo cáo
    y_pred = [1 if s >= THRESHOLD else 0 for s in y_scores]
    
    print("\n" + "="*50)
    print("📊 KẾT QUẢ TRÊN 15% TEST SET (UNSEEN DATA)")
    print("="*50)
    print(f"Accuracy: {accuracy_score(y_true, y_pred)*100:.2f}%")
    print(classification_report(y_true, y_pred, target_names=['Noise', 'Wake Word']))
    
    plt.figure(figsize=(12, 5))
    
    # Confusion Matrix
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Noise', 'Wake'], yticklabels=['Noise', 'Wake'])
    plt.title('Confusion Matrix (Test Set)')
    plt.ylabel('Thực tế')
    plt.xlabel('Dự đoán')
    
    # ROC Curve
    plt.subplot(1, 2, 2)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.legend(loc="lower right")
    plt.title('ROC Curve')
    
    plt.tight_layout()
    plt.savefig('test_set_evaluation.png')
    print("✅ Đã lưu biểu đồ: test_set_evaluation.png")
    plt.show()

if __name__ == "__main__":
    run_evaluation()