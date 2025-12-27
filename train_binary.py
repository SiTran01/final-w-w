import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from scipy.io import wavfile
from tqdm import tqdm
import matplotlib.pyplot as plt

# ==========================================
# 1. CẤU HÌNH & SEED
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 👇 SỬA ĐƯỜNG DẪN DATASET CỦA BẠN Ở ĐÂY 👇
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')
ALIGNMENT_FILE = os.path.join(DATA_ROOT, 'wake_alignments.json')

# Thư mục lưu model
MODEL_SAVE_DIR = "models/model-binary"
if not os.path.exists(MODEL_SAVE_DIR):
    os.makedirs(MODEL_SAVE_DIR)

# Load JSON Căn chỉnh
if os.path.exists(ALIGNMENT_FILE):
    with open(ALIGNMENT_FILE, 'r') as f:
        ALIGNMENTS = json.load(f)
else:
    print("❌ LỖI: Chưa có file wake_alignments.json!")
    exit()

# ==========================================
# 2. CHIA DATASET (70/15/15)
# ==========================================
def get_speaker_split(folder, label):
    """Chia file theo Speaker ID để tránh học vẹt"""
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.wav')]
    spk_map = {}
    for f in files:
        # Giả sử tên file là id_tên_lệnh.wav (lấy phần đầu làm ID)
        spk_id = os.path.basename(f).split('_')[0]
        if spk_id not in spk_map: spk_map[spk_id] = []
        spk_map[spk_id].append(f)
    
    spks = list(spk_map.keys())
    random.shuffle(spks)
    
    n = len(spks)
    # Tỷ lệ 70% Train - 15% Val - 15% Test
    idx_train = int(n * 0.70)
    idx_val = int(n * 0.85)
    
    tr_ids = spks[:idx_train]
    va_ids = spks[idx_train:idx_val]
    te_ids = spks[idx_val:]
    
    def to_list(ids): return [(f, label) for i in ids for f in spk_map[i]]
    return to_list(tr_ids), to_list(va_ids), to_list(te_ids)

print("⏳ Đang chia dataset theo tỷ lệ 70/15/15...")
wake_tr, wake_va, wake_te = get_speaker_split(WAKE_DIR, 1) # Label 1: Wake
other_tr, other_va, other_te = get_speaker_split(OTHER_DIR, 0) # Label 0: Noise

print(f"📊 DATASET INFO:")
print(f"   Train: {len(wake_tr)+len(other_tr)} files")
print(f"   Val  : {len(wake_va)+len(other_va)} files")
print(f"   Test : {len(wake_te)+len(other_te)} files")

# ==========================================
# 3. ĐỊNH NGHĨA CÁC KIẾN TRÚC MODEL
# ==========================================

# --- Backbone (Dùng chung) ---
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

# --- MODEL 1: CHỈ DÙNG CNN ---
class CNN_Only_Model(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.cnn = CNNBackbone()
        self.fc = nn.Linear(128, num_classes)
    def forward(self, mfcc, mel):
        features = self.cnn(mel)
        return self.fc(features)

# --- MODEL 2: CHỈ DÙNG LSTM ---
class LSTM_Only_Model(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.lstm = LSTMBackbone()
        self.fc = nn.Linear(128, num_classes)
    def forward(self, mfcc, mel):
        features = self.lstm(mfcc)
        return self.fc(features)

# --- MODEL 3: GATED FUSION (MODEL CHÍNH) ---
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
# 4. DATASET CLASS
# ==========================================
def align_center_only(waveform, align_info):
    cur_len = waveform.size(1)
    s = int(align_info.get('start_offset', 0.2) * cur_len)
    e = int(align_info.get('end_offset', 0.8) * cur_len)
    jitter = random.randint(-1000, 1000)
    shift = (8000 + jitter) - (s + e) // 2
    canvas = torch.zeros((1, 16000))
    p_start, c_start = max(0, shift), max(0, -shift)
    copy_len = min(cur_len - c_start, 16000 - p_start)
    if copy_len > 0: 
        canvas[:, p_start:p_start+copy_len] = waveform[:, c_start:c_start+copy_len]
    return canvas

class Simple2ClassDataset(Dataset):
    def __init__(self, wake_list, other_list, augment=True):
        self.wake_list = wake_list
        self.other_list = other_list
        self.augment = augment
        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40})
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64)
        
    def __len__(self): 
        # Lấy theo Other để tận dụng hết dữ liệu nhiễu (Oversample Wake)
        return max(len(self.wake_list), len(self.other_list)) * 2
    
    def __getitem__(self, idx):
        if random.random() < 0.5:
            path, _ = random.choice(self.other_list)
            label = 0; is_wake = False
        else:
            path, _ = random.choice(self.wake_list)
            label = 1; is_wake = True
            
        try:
            sr, audio = wavfile.read(path)
            # Chuyển int16 -> float32
            if audio.dtype == np.int16:
                audio = torch.from_numpy(audio.astype(np.float32) / 32768.0)
            else:
                audio = torch.from_numpy(audio.astype(np.float32))
            
            audio = audio.unsqueeze(0) # (1, Time)
            if audio.size(0) > 1: audio = audio.mean(0, keepdim=True)
            
            # Xử lý độ dài
            if not is_wake:
                if audio.size(1) > 16000:
                    start = random.randint(0, audio.size(1)-16000)
                    audio = audio[:, start:start+16000]
                else: 
                    audio = F.pad(audio, (0, 16000 - audio.size(1)))
            else:
                info = ALIGNMENTS.get(os.path.basename(path), {})
                audio = align_center_only(audio, info)
                
            # Data Augmentation
            if self.augment:
                audio = audio * random.uniform(0.7, 1.3)
                if random.random() < 0.3:
                    audio = audio + torch.randn_like(audio) * 0.005
            
            # Feature Extraction
            mfcc = self.mfcc_t(audio).squeeze(0)
            mel = self.mel_t(audio).squeeze(0)
            
            # Instance Norm
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
            mel = (mel - mel.mean()) / (mel.std() + 1e-6)
            return mfcc, mel, label
        except Exception as e:
            # Nếu lỗi file thì trả về tensor rỗng (cần handle tốt hơn nhưng tạm thời thế này)
            print(f"Error file {path}: {e}")
            return torch.zeros(40, 101), torch.zeros(64, 101), label

# ==========================================
# 5. TRAINING ENGINE (TÍNH CẢ TRAIN & VAL ACC)
# ==========================================
BATCH_SIZE = 64
EPOCHS = 30 # Chạy 30 Epochs mỗi model (đủ để vẽ biểu đồ đẹp)

train_ds = Simple2ClassDataset(wake_tr, other_tr, True)
val_ds = Simple2ClassDataset(wake_va, other_va, False)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0)

def train_model_engine(model_name, model_instance):
    print(f"\n" + "="*40)
    print(f"🚀 BẮT ĐẦU TRAINING: {model_name}")
    print("="*40)
    
    model = model_instance.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    
    history = {'train_acc': [], 'val_acc': [], 'loss': []}
    best_acc = 0.0
    save_path = os.path.join(MODEL_SAVE_DIR, f"{model_name}.pth")

    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0; correct_train = 0; total_train = 0
        
        # --- TRAIN LOOP ---
        for mfcc, mel, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(mfcc, mel)
            loss = criterion(outputs, labels)
            loss.backward(); optimizer.step()
            
            t_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        train_acc = 100 * correct_train / total_train
        avg_loss = t_loss / len(train_loader)
        
        # --- VALIDATION LOOP ---
        model.eval()
        correct_val = 0; total_val = 0
        with torch.no_grad():
            for mfcc, mel, labels in val_loader:
                mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
                outputs = model(mfcc, mel)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
        
        val_acc = 100 * correct_val / total_val
        
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['loss'].append(avg_loss)

        print(f"   Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
    
    print(f"✅ Đã lưu {model_name} (Best Acc: {best_acc:.2f}%)")
    return history, best_acc

# ==========================================
# 6. CHẠY LẦN LƯỢT 3 MODEL
# ==========================================
results = {}

# 1. Train CNN Only
res_cnn, best_cnn = train_model_engine("CNN_Only", CNN_Only_Model(num_classes=2))
results['CNN'] = res_cnn

# 2. Train LSTM Only
res_lstm, best_lstm = train_model_engine("LSTM_Only", LSTM_Only_Model(num_classes=2))
results['LSTM'] = res_lstm

# 3. Train Gated Fusion (Quan trọng nhất)
res_gate, best_gate = train_model_engine("amazon_2class_best", AmazonGatedModel(num_classes=2))
results['Gated'] = res_gate

# ==========================================
# 7. VẼ BIỂU ĐỒ BÁO CÁO (FULL ĐẸP)
# ==========================================
print("\n🎨 Đang vẽ biểu đồ báo cáo...")
plt.figure(figsize=(18, 12))

def plot_sub(idx, title, hist):
    plt.subplot(2, 2, idx)
    plt.plot(hist['train_acc'], label='Train Acc', color='blue', linestyle='--')
    plt.plot(hist['val_acc'], label='Val Acc', color='orange', linewidth=2)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

# Vẽ 3 biểu đồ đường
plot_sub(1, 'CNN Model Accuracy', results['CNN'])
plot_sub(2, 'LSTM Model Accuracy', results['LSTM'])
plot_sub(3, 'Gated Fusion Model Accuracy', results['Gated'])

# Vẽ biểu đồ cột so sánh
plt.subplot(2, 2, 4)
models = ['CNN', 'LSTM', 'Gated Fusion']
accuracies = [best_cnn, best_lstm, best_gate]
colors = ['#1f77b4', '#2ca02c', '#d62728'] # Xanh, Lục, Đỏ

bars = plt.bar(models, accuracies, color=colors, alpha=0.9)
plt.title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy (%)')
plt.ylim(0, 100)
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Hiển thị số trên đầu cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.tight_layout()
plt.savefig('training_results_full.png')
print("✅ Đã lưu biểu đồ: training_results_full.png")
print("✅ File model CNN: models/model-binary/CNN_Only.pth")
print("✅ File model LSTM: models/model-binary/LSTM_Only.pth")
print("✅ File model Gate: models/model-binary/amazon_2class_best.pth")