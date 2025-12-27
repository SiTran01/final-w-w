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
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- ĐƯỜNG DẪN DỮ LIỆU ---
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')
ALIGNMENT_FILE = os.path.join(DATA_ROOT, 'wake_alignments.json')

with open(ALIGNMENT_FILE, 'r') as f:
    ALIGNMENTS = json.load(f)

# ==========================================
# 2. CHIA DATASET (Speaker Independent)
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

wake_tr, wake_va, wake_te = get_speaker_split(WAKE_DIR, 1)
other_tr, other_va, other_te = get_speaker_split(OTHER_DIR, 0)

print(f"📊 DATASET: Train={len(wake_tr+other_tr)} | Val={len(wake_va+other_va)}")

# ==========================================
# 3. MODEL ARCHITECTURE (Gated Fusion)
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
# 4. ALIGNMENT LOGIC (START->8000, END->13500)
# ==========================================
def align_amazon_style(waveform, align_info, target_type):
    cur_len = waveform.size(1)
    s = int(align_info.get('start_offset', 0.2) * cur_len)
    e = int(align_info.get('end_offset', 0.8) * cur_len)
    
    # Jitter nhẹ (+/- 200 samples)
    jitter = random.randint(-200, 200)

    if target_type == 1: 
        # CENTER: Tâm từ nằm giữa (8000)
        shift = 8000 - (s + e) // 2 + jitter
    elif target_type == 2: 
        # START: Đầu từ nằm giữa (8000) - Post Center
        shift = 8000 - s + jitter 
    else: 
        # END: Đuôi từ nằm ở 13500 (Cách cuối 0.15s)
        # Để đảm bảo Start lên trước, End lên sau
        shift = 13500 - e + jitter 

    canvas = torch.zeros((1, 16000))
    p_start, c_start = max(0, shift), max(0, -shift)
    copy_len = min(cur_len - c_start, 16000 - p_start)
    if copy_len > 0: canvas[:, p_start:p_start+copy_len] = waveform[:, c_start:c_start+copy_len]
    return canvas

class AmazonDataset(Dataset):
    def __init__(self, wake_list, other_list, augment=True):
        self.wake_list = wake_list; self.other_list = other_list; self.augment = augment
        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40})
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64)
    def __len__(self): return len(self.wake_list) * 4
    def __getitem__(self, idx):
        r = random.random()
        # Tỷ lệ Batch: 50% Noise, 25% Center, 12.5% Start, 12.5% End
        if r < 0.5: path, _ = random.choice(self.other_list); label, is_wake = 0, False
        elif r < 0.75: path, _ = random.choice(self.wake_list); label, is_wake = 1, True
        elif r < 0.875: path, _ = random.choice(self.wake_list); label, is_wake = 2, True
        else: path, _ = random.choice(self.wake_list); label, is_wake = 3, True
        
        sr, audio = wavfile.read(path)
        audio = torch.from_numpy(audio.astype(np.float32) / 32768.0).unsqueeze(0)
        if audio.size(0) > 1: audio = audio.mean(0, keepdim=True)
        
        if not is_wake:
            if audio.size(1) > 16000:
                start = random.randint(0, audio.size(1)-16000); audio = audio[:, start:start+16000]
            else: audio = F.pad(audio, (0, 16000 - audio.size(1)))
        else:
            info = ALIGNMENTS.get(os.path.basename(path), {}); audio = align_amazon_style(audio, info, label)
            
        if self.augment:
            audio = audio * random.uniform(0.7, 1.3) # Volume
            if random.random() < 0.3: audio += torch.randn_like(audio) * 0.005 # Noise
            
        mfcc, mel = self.mfcc_t(audio).squeeze(0), self.mel_t(audio).squeeze(0)
        return (mfcc-mfcc.mean())/(mfcc.std()+1e-6), (mel-mel.mean())/(mel.std()+1e-6), label

# ==========================================
# 5. TRAINING LOOP
# ==========================================
train_loader = DataLoader(AmazonDataset(wake_tr, other_tr, True), batch_size=64, shuffle=True, num_workers=0)
val_loader = DataLoader(AmazonDataset(wake_va, other_va, False), batch_size=64, num_workers=0)

model = AmazonGatedModel().to(device)

# Bỏ weight extreme, chỉ giữ Label Smoothing 0.1
criterion = nn.CrossEntropyLoss(label_smoothing=0.1) 
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=1e-4)

print("\n🚀 START TRAINING (Logic: Start@8000 -> End@13500)...")
for epoch in range(40):
    model.train(); t_loss = 0
    for mfcc, mel, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(mfcc, mel), labels)
        loss.backward(); optimizer.step(); t_loss += loss.item()
    
    model.eval(); correct = 0; total = 0
    with torch.no_grad():
        for mfcc, mel, labels in val_loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            correct += (model(mfcc, mel).argmax(1) == labels).sum().item()
            total += labels.size(0)
            
    print(f"   Epoch {epoch+1} | Loss: {t_loss/len(train_loader):.4f} | Val Acc: {100*correct/total:.2f}%")

torch.save(model.state_dict(), "amazon_best_model.pth")
print("\n✅ DONE. Model saved as 'amazon_best_model.pth'")