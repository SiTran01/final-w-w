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

# ==========================================
# 1. CẤU HÌNH & SEED
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')
ALIGNMENT_FILE = os.path.join(DATA_ROOT, 'wake_alignments.json')

# Load JSON Căn chỉnh
if os.path.exists(ALIGNMENT_FILE):
    with open(ALIGNMENT_FILE, 'r') as f:
        ALIGNMENTS = json.load(f)
else:
    print("❌ LỖI: Chưa có file wake_alignments.json. Chạy tool generate_json.py trước!")
    exit()

# ==========================================
# 2. CHIA DATASET
# ==========================================
def get_speaker_split(folder, label):
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.wav')]
    spk_map = {}
    for f in files:
        spk_id = os.path.basename(f).split('_')[0]
        if spk_id not in spk_map: spk_map[spk_id] = []
        spk_map[spk_id].append(f)
    
    spks = list(spk_map.keys())
    random.shuffle(spks)
    
    n = len(spks)
    tr_ids = spks[:int(n*0.7)]
    va_ids = spks[int(n*0.7):int(n*0.85)]
    te_ids = spks[int(n*0.85):]
    
    def to_list(ids): return [(f, label) for i in ids for f in spk_map[i]]
    return to_list(tr_ids), to_list(va_ids), to_list(te_ids)

wake_tr, wake_va, wake_te = get_speaker_split(WAKE_DIR, 1) # Label 1: Wake
other_tr, other_va, other_te = get_speaker_split(OTHER_DIR, 0) # Label 0: Noise

print(f"📊 DATASET INFO:")
print(f"   - Wake Files : {len(wake_tr) + len(wake_va) + len(wake_te)}")
print(f"   - Other Files: {len(other_tr) + len(other_va) + len(other_te)}")
print("   -> Đã kích hoạt chế độ Oversampling để cân bằng dữ liệu 1:1")

# ==========================================
# 3. MODEL ARCHITECTURE (2 CLASS)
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
# 4. DATASET & ALIGNMENT (CENTER ONLY)
# ==========================================
def align_center_only(waveform, align_info):
    cur_len = waveform.size(1)
    s = int(align_info.get('start_offset', 0.2) * cur_len)
    e = int(align_info.get('end_offset', 0.8) * cur_len)
    
    # Jitter +/- 1000 mẫu (~60ms) để model không học vẹt
    jitter = random.randint(-1000, 1000)
    
    # Đưa tâm từ khóa về vị trí 8000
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
        # SỬA Ở ĐÂY: Lấy max(Wake, Other) * 2 để tận dụng hết 12k file nhiễu
        return max(len(self.wake_list), len(self.other_list)) * 2
    
    def __getitem__(self, idx):
        # 50% chọn Wake, 50% chọn Noise
        if random.random() < 0.5:
            # Chọn Noise (Lấy ngẫu nhiên từ list Other 12k file)
            path, _ = random.choice(self.other_list)
            label = 0 
            is_wake = False
        else:
            # Chọn Wake (Lấy ngẫu nhiên từ list Wake 4k file -> sẽ được bốc lặp lại)
            path, _ = random.choice(self.wake_list)
            label = 1
            is_wake = True
            
        sr, audio = wavfile.read(path)
        audio = torch.from_numpy(audio.astype(np.float32) / 32768.0).unsqueeze(0)
        if audio.size(0) > 1: audio = audio.mean(0, keepdim=True)
        
        if not is_wake:
            # Noise: Cắt ngẫu nhiên
            if audio.size(1) > 16000:
                start = random.randint(0, audio.size(1)-16000)
                audio = audio[:, start:start+16000]
            else: 
                audio = F.pad(audio, (0, 16000 - audio.size(1)))
        else:
            # Wake Word: Dùng JSON để Căn giữa
            info = ALIGNMENTS.get(os.path.basename(path), {})
            audio = align_center_only(audio, info)
            
        # Augmentation (Quan trọng khi oversample Wake Word)
        if self.augment:
            audio = audio * random.uniform(0.7, 1.3) # Gain
            if random.random() < 0.3: # Add Gaussian Noise
                audio = audio + torch.randn_like(audio) * 0.005
                
        mfcc, mel = self.mfcc_t(audio).squeeze(0), self.mel_t(audio).squeeze(0)
        
        # Instance Norm
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        
        return mfcc, mel, label

# ==========================================
# 5. TRAINING LOOP
# ==========================================
BATCH_SIZE = 64
train_ds = Simple2ClassDataset(wake_tr, other_tr, True)
val_ds = Simple2ClassDataset(wake_va, other_va, False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0)

model = AmazonGatedModel(num_classes=2).to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)

print(f"\n🚀 Bắt đầu Training (2 Class: Wake vs Noise)")
print(f"   -> Steps per epoch: {len(train_loader)}")

best_acc = 0.0

for epoch in range(40):
    model.train(); t_loss = 0
    for mfcc, mel, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(mfcc, mel)
        loss = criterion(outputs, labels)
        loss.backward(); optimizer.step(); t_loss += loss.item()
    
    # Validation
    model.eval(); correct = 0; total = 0
    with torch.no_grad():
        for mfcc, mel, labels in val_loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            outputs = model(mfcc, mel)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    val_acc = 100 * correct / total
    print(f"   Epoch {epoch+1} | Loss: {t_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")
    
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "amazon_2class_best.pth")
        print("   --> 💾 Đã lưu model tốt nhất!")

print(f"\n✅ Training hoàn tất! Best Accuracy: {best_acc:.2f}%")
print("Model đã lưu tại: amazon_2class_best.pth")