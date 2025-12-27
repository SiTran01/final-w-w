import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from scipy.io import wavfile

# ================= 1. CẤU HÌNH & THIẾT LẬP =================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# !!! ĐỔI ĐƯỜNG DẪN NÀY THÀNH CỦA BẠN !!!
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"

# ================= 2. CÁC HÀM HỖ TRỢ (ALIGNMENT & LOAD DATA) =================

def load_audio_files_from_folder(folder_path):
    audio_files = []
    if os.path.exists(folder_path):
        for file in os.listdir(folder_path):
            if file.endswith('.wav'):
                audio_files.append(os.path.join(folder_path, file))
    return audio_files

def align_waveform_method2(waveform, original_sr, alignment_info, target_type, target_len=16000):
    """Hàm căn chỉnh vị trí từ khóa trong khung hình 1s"""
    current_len = waveform.size(1)
    ww_start = int(alignment_info.get('start_offset', 0.2) * current_len)
    ww_end = int(alignment_info.get('end_offset', 0.8) * current_len)
    ww_center = (ww_start + ww_end) // 2
    
    shift = 0
    if target_type == 1: # Center
        shift = (target_len // 2) - ww_center
    elif target_type == 2: # Start
        shift = (target_len // 2) - ww_start
    elif target_type == 3: # End
        margin = 160 # 10ms margin
        shift = (target_len - margin) - ww_end
        
    canvas = torch.zeros((1, target_len))
    paste_start = max(0, shift)
    cut_start = max(0, -shift)
    available_len = current_len - cut_start
    space_on_canvas = target_len - paste_start
    copy_len = min(available_len, space_on_canvas)
    
    if copy_len > 0:
        canvas[:, paste_start : paste_start + copy_len] = waveform[:, cut_start : cut_start + copy_len]
    return canvas

# ================= 3. MODEL ARCHITECTURE (FULL) =================
# Định nghĩa đầy đủ để không bị lỗi NameError

class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.adaptive_pool(x).view(x.size(0), -1)
        return x

class LSTMBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 64, 2, batch_first=True, bidirectional=True)
    def forward(self, x):
        x = x.transpose(1, 2)
        _, (h, _) = self.lstm(x)
        return torch.cat([h[-2], h[-1]], dim=1)

class GatedFusionMultiAlign(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm_backbone = LSTMBackbone()
        self.cnn_backbone = CNNBackbone()
        lstm_dim = 128
        cnn_dim = 128
        self.gate_lstm = nn.Linear(lstm_dim, lstm_dim)
        self.gate_cnn = nn.Linear(cnn_dim, cnn_dim)
        self.dropout = nn.Dropout(0.3)
        # 4 Classes: 0: Other, 1: Center, 2: Start, 3: End
        self.fc = nn.Linear(lstm_dim + cnn_dim, 4) 
        
    def forward(self, mfcc, mel):
        l_feat = self.lstm_backbone(mfcc)
        c_feat = self.cnn_backbone(mel)
        g_l = torch.sigmoid(self.gate_lstm(l_feat))
        g_c = torch.sigmoid(self.gate_cnn(c_feat))
        fused = torch.cat([l_feat * g_l, c_feat * g_c], dim=1)
        return self.fc(self.dropout(fused))

# ================= 4. PREPARE DATA =================

ALIGNMENT_FILE = os.path.join(DATA_ROOT, 'wake_alignments.json')
ALIGNMENTS = {}
if os.path.exists(ALIGNMENT_FILE):
    with open(ALIGNMENT_FILE, 'r') as f:
        ALIGNMENTS = json.load(f)

wake_files = load_audio_files_from_folder(os.path.join(DATA_ROOT, 'wake'))
other_files = load_audio_files_from_folder(os.path.join(DATA_ROOT, 'other'))
print(f"Found: {len(wake_files)} Wake files | {len(other_files)} Other files")

# --- SPLIT & BALANCE ---
def split_files(files, ratio=0.85):
    random.shuffle(files)
    split_idx = int(len(files) * ratio)
    return files[:split_idx], files[split_idx:]

wake_train, wake_val = split_files(wake_files, 0.85)
other_train, other_val = split_files(other_files, 0.85)

# Balance Train Set (Upsampling)
target_len = max(len(wake_train), len(other_train))
def balance_data(data_list, target_len):
    if len(data_list) == 0: return []
    factor = target_len // len(data_list)
    remainder = target_len % len(data_list)
    return data_list * factor + data_list[:remainder]

# Tạo list dữ liệu cuối cùng
# Label 1: Wake (sẽ chia sub-class sau), Label 0: Other
train_list = [(f, 1) for f in balance_data(wake_train, target_len)] + \
             [(f, 0) for f in balance_data(other_train, target_len)]
val_list = [(f, 1) for f in wake_val] + [(f, 0) for f in other_val]

random.shuffle(train_list)
print(f"Final Train Size: {len(train_list)} (Balanced) | Val Size: {len(val_list)}")

# Load Background Noise
noise_dir = os.path.join(DATA_ROOT, '_background_noise_')
bg_noises = []
if os.path.exists(noise_dir):
    for nf in os.listdir(noise_dir):
        try:
            _, a = wavfile.read(os.path.join(noise_dir, nf))
            a = torch.from_numpy(a.astype(np.float32)).unsqueeze(0)
            if len(a.shape)>1: a=a.mean(0, keepdim=True)
            bg_noises.append(a)
        except: pass

# Transforms
mel_transform = T.MelSpectrogram(sample_rate=16000, n_fft=512, hop_length=160, n_mels=64)
mfcc_transform = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 512, 'hop_length': 160, 'n_mels': 64})

# ================= 5. DATASET CLASS =================

class MultiAlignedDataset(Dataset):
    def __init__(self, data_list, augment=False):
        self.data = data_list
        self.augment = augment 
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        audio_path, is_wake = self.data[idx]
        filename = os.path.basename(audio_path)
        
        # Robust Audio Load
        try:
            sr, audio = wavfile.read(audio_path)
            # Normalize based on dtype
            if audio.dtype == np.int16: 
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype == np.int32: 
                audio = audio.astype(np.float32) / 2147483648.0
            elif audio.dtype == np.uint8:
                audio = (audio.astype(np.float32) - 128) / 128.0
            elif audio.dtype == np.float32:
                pass # Already float
            
            waveform = torch.from_numpy(audio).unsqueeze(0)
            if waveform.size(0) > 1: waveform = waveform.mean(dim=0, keepdim=True)
        except Exception as e:
            # print(f"Error loading {filename}: {e}")
            waveform = torch.zeros(1, 16000)
            is_wake = 0

        target_label = 0
        
        if is_wake == 0:
            # === NEGATIVE (OTHER/TRAP) ===
            target_label = 0
            if waveform.size(1) < 16000:
                waveform = F.pad(waveform, (0, 16000 - waveform.size(1)))
            else:
                # Random Crop: Quan trọng để học được bẫy ở nhiều vị trí
                if self.augment:
                    start = random.randint(0, waveform.size(1) - 16000)
                    waveform = waveform[:, start:start+16000]
                else:
                    waveform = waveform[:, :16000]
        else:
            # === POSITIVE (WAKE) ===
            rand = random.random()
            if rand < 0.5:   align_type, target_label = 1, 1 # Center
            elif rand < 0.75: align_type, target_label = 2, 2 # Start
            else:            align_type, target_label = 3, 3 # End
            
            align_info = ALIGNMENTS.get(filename, {'start_offset': 0.2, 'end_offset': 0.8})
            waveform = align_waveform_method2(waveform, sr, align_info, align_type)

            if self.augment:
                jitter = random.randint(-500, 500)
                waveform = torch.roll(waveform, shifts=jitter, dims=1)

        # Augmentation (Noise & Gain)
        if self.augment:
            gain = 10 ** (random.uniform(-5, 5) / 20.0)
            waveform = waveform * gain
            
            if bg_noises and random.random() > 0.5:
                noise = random.choice(bg_noises)
                if noise.size(1) > 16000:
                    start = random.randint(0, noise.size(1) - 16000)
                    noise = noise[:, start:start+16000]
                else:
                    noise = F.pad(noise, (0, 16000 - noise.size(1)))
                
                snr_db = random.uniform(3, 15)
                sig_pow = waveform.pow(2).mean()
                noise_pow = noise.pow(2).mean()
                if noise_pow > 0:
                    scale = torch.sqrt(sig_pow / (10**(snr_db/10) * noise_pow + 1e-10))
                    waveform = waveform + scale * noise

        mfcc = mfcc_transform(waveform).squeeze(0)
        mel = mel_transform(waveform).squeeze(0)
        
        # Instance Norm
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-10)
        mel = (mel - mel.mean()) / (mel.std() + 1e-10)
        
        return mfcc, mel, target_label

# ================= 6. TRAINING LOOP =================

BATCH_SIZE = 64
train_ds = MultiAlignedDataset(train_list, augment=True)
val_ds = MultiAlignedDataset(val_list, augment=False)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

model = GatedFusionMultiAlign().to(device)

# --- TRỌNG SỐ LOSS QUAN TRỌNG ---
# [Other, Center, Start, End]
# Weight 2.0 cho Other -> Ép model học Trap kỹ gấp đôi Wake
weights = torch.tensor([2.0, 1.0, 1.0, 1.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

print("\n=== START TRAINING ===")
print(f"Class Weights: {weights}")

best_val_acc = 0
NUM_EPOCHS = 40

for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for mfcc, mel, labels in train_loader:
        mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(mfcc, mel)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    train_acc = 100. * correct / total

    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    
    # Biến để soi accuracy của riêng class Trap
    class_correct = list(0. for i in range(4))
    class_total = list(0. for i in range(4))
    
    with torch.no_grad():
        for mfcc, mel, labels in val_loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            outputs = model(mfcc, mel)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
            
            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1

    val_acc = 100. * val_correct / val_total
    
    # Chỉ số quan trọng nhất: Khả năng bắt Trap (Other)
    trap_acc = 100 * class_correct[0] / (class_total[0] + 1e-5)
    wake_acc = 100 * (class_correct[1]+class_correct[2]+class_correct[3]) / (class_total[1]+class_total[2]+class_total[3]+1e-5)
    
    print(f"Epoch {epoch+1}: Loss {total_loss/len(train_loader):.4f} | Train Acc {train_acc:.1f}% | Val Acc {val_acc:.1f}%")
    print(f"   >>> [CHI TIẾT] Bắt Trap (Other): {trap_acc:.1f}% | Bắt Wake: {wake_acc:.1f}%")
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(DATA_ROOT, '..', 'best_balanced_model.pth'))
        print("   [SAVE] Đã lưu model tốt nhất.")
    
    scheduler.step(val_acc)

print("Done.")