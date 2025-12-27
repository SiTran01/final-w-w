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
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Set random seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"

# Load ground truth alignments (Bắt buộc phải có để căn chỉnh chính xác)
ALIGNMENT_FILE = os.path.join(DATA_ROOT, 'wake_alignments.json')
ALIGNMENTS = {}
if os.path.exists(ALIGNMENT_FILE):
    with open(ALIGNMENT_FILE, 'r') as f:
        ALIGNMENTS = json.load(f)
    print(f"[OK] Loaded ground truth alignments for {len(ALIGNMENTS)} files")
else:
    print(f"[WARNING] Ground truth alignments not found! Alignment quality will suffer.")

# ============================================================================
# 1. New Alignment Logic (Core of Method 2)
# ============================================================================

def align_waveform_method2(waveform, original_sr, alignment_info, target_type, target_len=16000):
    """
    Thực hiện căn chỉnh waveform theo 3 chế độ của bài báo Amazon.
    
    Args:
        waveform: Tensor (1, time)
        alignment_info: Dict chứa 'start_offset', 'end_offset' (tỉ lệ 0-1 trong file gốc)
        target_type: 
            1: Center-aligned [cite: 127]
            2: Start-aligned (Post-center: Start at window center) 
            3: End-aligned (End at window end) 
    """
    current_len = waveform.size(1)
    
    # Tính vị trí start/end thực tế (theo sample) trong file gốc
    # Lưu ý: alignment_info lưu offset tương đối trong file gốc
    ww_start = int(alignment_info.get('start_offset', 0.2) * current_len)
    ww_end = int(alignment_info.get('end_offset', 0.8) * current_len)
    ww_center = (ww_start + ww_end) // 2
    
    # Tính lượng dịch chuyển cần thiết (shift)
    shift = 0
    
    if target_type == 1: # Center Aligned: Đưa tâm từ khóa về giữa cửa sổ (sample 8000)
        target_pos = target_len // 2
        shift = target_pos - ww_center
        
    elif target_type == 2: # Start Aligned (Post-center): Đưa điểm bắt đầu về giữa cửa sổ 
        target_pos = target_len // 2
        shift = target_pos - ww_start
        
    elif target_type == 3: # End Aligned: Đưa điểm kết thúc về cuối cửa sổ 
        # Margin nhỏ (ví dụ 10ms = 160 samples) để tránh cắt sát quá
        margin = 160 
        target_pos = target_len - margin
        shift = target_pos - ww_end
        
    # Tạo canvas trắng (toàn số 0)
    canvas = torch.zeros((1, target_len))
    
    # Tính toán vị trí cắt dán
    # Vị trí trên canvas bắt đầu dán
    paste_start = max(0, shift)
    # Vị trí trên file gốc bắt đầu cắt (nếu shift âm nghĩa là phải cắt bớt đầu file)
    cut_start = max(0, -shift)
    
    # Độ dài đoạn âm thanh hợp lệ có thể copy
    available_len = current_len - cut_start
    space_on_canvas = target_len - paste_start
    copy_len = min(available_len, space_on_canvas)
    
    if copy_len > 0:
        canvas[:, paste_start : paste_start + copy_len] = waveform[:, cut_start : cut_start + copy_len]
        
    return canvas

# ============================================================================
# 2. Dataset Preparation (Updated for Multi-class)
# ============================================================================

def load_audio_files_from_folder(folder_path):
    audio_files = []
    if os.path.exists(folder_path):
        for file in os.listdir(folder_path):
            if file.endswith('.wav'):
                audio_files.append(os.path.join(folder_path, file))
    return audio_files

wake_folder = os.path.join(DATA_ROOT, 'wake')
other_folder = os.path.join(DATA_ROOT, 'other')
wake_files = load_audio_files_from_folder(wake_folder)
other_files = load_audio_files_from_folder(other_folder)

# Chia split (giữ nguyên logic split theo speaker của bạn)
def split_data_by_speaker(audio_files, label_idx, train_ratio=0.7, val_ratio=0.15):
    speaker_files = {}
    for filepath in audio_files:
        filename = os.path.basename(filepath)
        parts = filename.split('_')
        if len(parts) >= 2: speaker_id = f"{parts[0]}_{parts[1]}"
        else: speaker_id = parts[0]
        if speaker_id not in speaker_files: speaker_files[speaker_id] = []
        speaker_files[speaker_id].append(filepath)
    
    speakers = list(speaker_files.keys())
    random.shuffle(speakers)
    n_total = len(speakers)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_s = speakers[:n_train]
    val_s = speakers[n_train:n_train+n_val]
    test_s = speakers[n_train+n_val:]
    
    def get_samples(spk_list):
        samples = []
        for s in spk_list:
            samples.extend([(f, label_idx) for f in speaker_files[s]])
        return samples

    return get_samples(train_s), get_samples(val_s), get_samples(test_s)

# Label 0: Negative. Positive labels (1,2,3) handled in Dataset __getitem__
wake_train, wake_val, wake_test = split_data_by_speaker(wake_files, 1) # Label tạm là 1
other_train, other_val, other_test = split_data_by_speaker(other_files, 0) # Label là 0

# Cân bằng dữ liệu: Paper dùng tỉ lệ 50% Negative và 50% Positive (Positive chia nhỏ sau) 
# Ta sẽ giữ tỉ lệ 1:1 giữa Wake và Other trong dataset list.
def balance_list(wake_list, other_list):
    n = min(len(wake_list), len(other_list))
    # Hoặc force 1:1 bằng cách oversample wake
    if len(wake_list) < len(other_list):
        wake_list = wake_list * (len(other_list) // len(wake_list) + 1)
    return wake_list[:len(other_list)] + other_list

train_data = balance_list(wake_train, other_train)
val_data = balance_list(wake_val, other_val)
test_data = balance_list(wake_test, other_test)
random.shuffle(train_data)
random.shuffle(val_data)
random.shuffle(test_data)

print(f"Train samples: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

# Background noise loader
noise_dir = os.path.join(DATA_ROOT, '_background_noise_')
noise_files = [f for f in os.listdir(noise_dir) if f.endswith('.wav')]
bg_noises = []
for nf in noise_files:
    try:
        _, a = wavfile.read(os.path.join(noise_dir, nf))
        a = torch.from_numpy(a.astype(np.float32)).unsqueeze(0)
        if len(a.shape)>1: a=a.mean(0, keepdim=True)
        bg_noises.append(a)
    except: pass

# Transforms
SAMPLE_RATE = 16000
mel_transform = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=512, hop_length=160, n_mels=64)
mfcc_transform = T.MFCC(sample_rate=SAMPLE_RATE, n_mfcc=40, melkwargs={'n_fft': 512, 'hop_length': 160, 'n_mels': 64})

# ============================================================================
# 3. Method 2 Dataset Class
# ============================================================================

class MultiAlignedDataset(Dataset):
    def __init__(self, data_list, augment=False):
        self.data = data_list
        self.augment = augment
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        audio_path, is_wake = self.data[idx]
        filename = os.path.basename(audio_path)
        
        # Load audio
        sr, audio = wavfile.read(audio_path)
        if audio.dtype == np.int16: audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32: audio = audio.astype(np.float32) / 2147483648.0
        waveform = torch.from_numpy(audio).unsqueeze(0)
        if waveform.size(0) > 1: waveform = waveform.mean(dim=0, keepdim=True)
        
        target_label = 0
        
        if is_wake == 0:
            # === NEGATIVE SAMPLE ===
            target_label = 0
            # Pad or trim simple center
            if waveform.size(1) < 16000:
                waveform = F.pad(waveform, (0, 16000 - waveform.size(1)))
            else:
                waveform = waveform[:, :16000]
                
        else:
            # === POSITIVE SAMPLE (Wake Word) ===
            # Xác định kiểu căn chỉnh (Alignment Type)
            # Paper: 25% Center, 12.5% Start, 12.5% End (trong tổng batch)
            # Vì ta đã trộn 50% Wake / 50% Other, nên trong nhóm Wake:
            # - 50% Center
            # - 25% Start
            # - 25% End
            
            rand = random.random()
            if rand < 0.5:
                align_type = 1 # Center
                target_label = 1
            elif rand < 0.75:
                align_type = 2 # Start (Post-center)
                target_label = 2
            else:
                align_type = 3 # End
                target_label = 3
            
            # Lấy thông tin alignment từ JSON
            align_info = ALIGNMENTS.get(filename, {'start_offset': 0.2, 'end_offset': 0.8})
            
            # Thực hiện căn chỉnh theo Method 2
            waveform = align_waveform_method2(waveform, sr, align_info, align_type)
            
            # Apply jitter (dịch chuyển nhỏ ngẫu nhiên) để tăng tính tổng quát [cite: 166]
            if self.augment:
                jitter = random.randint(-800, 800) # +/- 50ms
                waveform = torch.roll(waveform, shifts=jitter, dims=1)

        # Common Augmentation (Noise, Gain)
        if self.augment:
            gain = 10 ** (random.uniform(-6, 6) / 20.0)
            waveform = waveform * gain
            if bg_noises and random.random() > 0.7:
                noise = random.choice(bg_noises)
                # ... (Logic mix noise giữ nguyên như cũ) ...
                if noise.size(1) > 16000:
                    start = random.randint(0, noise.size(1) - 16000)
                    noise = noise[:, start:start+16000]
                else:
                    noise = F.pad(noise, (0, 16000 - noise.size(1)))
                snr_db = random.uniform(5, 15)
                sig_pow = waveform.pow(2).mean()
                noise_pow = noise.pow(2).mean()
                scale = torch.sqrt(sig_pow / (10**(snr_db/10) * noise_pow + 1e-10))
                waveform = waveform + scale * noise

        # Features
        mfcc = mfcc_transform(waveform).squeeze(0)
        mel = mel_transform(waveform).squeeze(0)
        
        # Instance Norm
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-10)
        mel = (mel - mel.mean()) / (mel.std() + 1e-10)
        
        return mfcc, mel, target_label

# Create Loaders
BATCH_SIZE = 128
train_ds = MultiAlignedDataset(train_data, augment=True)
val_ds = MultiAlignedDataset(val_data, augment=False)
test_ds = MultiAlignedDataset(test_data, augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# ============================================================================
# 4. Models (Updated Output to 4 Classes)
# ============================================================================
# NUM_CLASSES = 4 (Neg, Center, Start, End)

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
        
        # METHOD 2 CHANGE: Output size is 4
        # 0: Neg, 1: Center, 2: Start, 3: End
        self.fc = nn.Linear(lstm_dim + cnn_dim, 4) 
        
    def forward(self, mfcc, mel):
        l_feat = self.lstm_backbone(mfcc)
        c_feat = self.cnn_backbone(mel)
        
        g_l = torch.sigmoid(self.gate_lstm(l_feat))
        g_c = torch.sigmoid(self.gate_cnn(c_feat))
        
        fused = torch.cat([l_feat * g_l, c_feat * g_c], dim=1)
        return self.fc(self.dropout(fused))

# ============================================================================
# 5. Training Loop (Standard Classification)
# ============================================================================

model = GatedFusionMultiAlign().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

# Weighting: Negative chiếm 50%, các lớp kia ít hơn. 
# Có thể cân nhắc weight để model chú trọng các lớp 1,2,3
# weights = torch.tensor([1.0, 2.0, 2.0, 2.0]).to(device)
criterion = nn.CrossEntropyLoss() 

def train_epoch(loader):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for mfcc, mel, labels in loader:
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
    return total_loss / len(loader), 100. * correct / total

def eval_epoch(loader):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    # Tracking accuracy per class
    class_correct = list(0. for i in range(4))
    class_total = list(0. for i in range(4))
    
    with torch.no_grad():
        for mfcc, mel, labels in loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            outputs = model(mfcc, mel)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1
                
    acc = 100. * correct / total
    
    print(f"    Class Acc -> Neg: {100*class_correct[0]/(class_total[0]+1e-5):.1f}% | "
          f"Center: {100*class_correct[1]/(class_total[1]+1e-5):.1f}% | "
          f"Start: {100*class_correct[2]/(class_total[2]+1e-5):.1f}% | "
          f"End: {100*class_correct[3]/(class_total[3]+1e-5):.1f}%")
          
    return total_loss / len(loader), acc

print("\nStarting Training (Method 2: Multi-aligned Output)...")
NUM_EPOCHS = 40
best_acc = 0

for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train_epoch(train_loader)
    val_loss, val_acc = eval_epoch(val_loader)
    
    scheduler.step(val_acc)
    print(f"Epoch {epoch+1}: Train Loss {train_loss:.4f} Acc {train_acc:.1f}% | Val Loss {val_loss:.4f} Acc {val_acc:.1f}%")
    
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), os.path.join(DATA_ROOT, '..', 'method2_model.pth'))
        print("  --> Saved Best Model")


# ==================== TRAIN 3 CLASSIFIER RIÊNG BIỆT (METHOD 2) ====================
print("\n=== Training 3 Separate Classifiers (Start, End, Output) ===")

def relabel_for_classifier(labels, target_class):
    # target_class: 1=center, 2=start, 3=end
    # output: 1 nếu đúng class, 0 nếu khác
    return torch.tensor([1 if l == target_class else 0 for l in labels])

def train_separate_classifier(target_class, name):
    print(f"\n[Classifier: {name}] Training for class {target_class}...")
    model = GatedFusionMultiAlign().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0
    NUM_EPOCHS = 30
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for mfcc, mel, labels in train_loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            bin_labels = relabel_for_classifier(labels, target_class).to(device)
            optimizer.zero_grad()
            outputs = model(mfcc, mel)
            # Chỉ lấy output 2 class: target và not-target
            out = torch.stack([outputs[:,target_class], 1-outputs[:,target_class]], dim=1)
            loss = criterion(out, bin_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = out.max(1)
            total += bin_labels.size(0)
            correct += predicted.eq(bin_labels).sum().item()
        train_acc = 100. * correct / total
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for mfcc, mel, labels in val_loader:
                mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
                bin_labels = relabel_for_classifier(labels, target_class).to(device)
                outputs = model(mfcc, mel)
                out = torch.stack([outputs[:,target_class], 1-outputs[:,target_class]], dim=1)
                loss = criterion(out, bin_labels)
                val_loss += loss.item()
                _, predicted = out.max(1)
                val_total += bin_labels.size(0)
                val_correct += predicted.eq(bin_labels).sum().item()
        val_acc = 100. * val_correct / val_total
        print(f"Epoch {epoch+1}: Train Acc {train_acc:.1f}% | Val Acc {val_acc:.1f}%")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(DATA_ROOT, f'..', f'{name}_model.pth'))
            print(f"  --> Saved Best {name} Model")

train_separate_classifier(1, "output")
train_separate_classifier(2, "start")
train_separate_classifier(3, "end")

print("Done.")

# Note về Inference (Dùng để tham khảo khi chạy thực tế):
"""
[cite: 125, 211]
Khi chạy streaming:
1. Chạy model liên tục trên buffer âm thanh trượt.
2. Theo dõi xác suất của các đầu ra (Posterior probabilities).
3. Đỉnh (peak) của đầu ra 'Center' (class 1) cho biết có Wake Word.
4. Tại thời điểm phát hiện, nhìn vào đỉnh của đầu ra 'Start' (class 2) và 'End' (class 3).
5. Thời gian thực tế = Thời gian hiện tại - độ trễ tương ứng của từng class.
   (Ví dụ: Start aligned post-center nghĩa là start cách hiện tại 0.5s)
"""