"""
Simple CNN+LSTM Classifier for Wake Word Detection
Architecture từ ww_ai.ipynb - đơn giản, nhẹ, hiệu quả cao (90% accuracy)
"""
import os
import json
import random
import numpy as np
import argparse
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio

# ==================== SEED & DEVICE ====================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ==================== ARGUMENT PARSER ====================
parser = argparse.ArgumentParser(description='Simple CNN+LSTM Wake Word Classifier')
parser.add_argument('--train_manifest', type=str, default='./datasets/train_balanced.json', help='Training manifest')
parser.add_argument('--dev_manifest', type=str, default='./datasets/dev.json', help='Validation manifest')
parser.add_argument('--test_manifest', type=str, default='./datasets/test.json', help='Test manifest')
parser.add_argument('--noise_dir', type=str, default='./datasets/_background_noise_', help='Background noise directory')
parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs')
parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
parser.add_argument('--output_dir', type=str, default='./runs/simple_cnn_lstm', help='Output directory')
parser.add_argument('--use_augmentation', type=bool, default=True, help='Use data augmentation')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ==================== CONSTANTS ====================
SAMPLE_RATE = 16000
CLIP_SAMPLES = SAMPLE_RATE  # 1 second
n_mels = 64
n_mfcc = 40

# ==================== TRANSFORMS ====================
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    hop_length=256,
    n_mels=n_mels,
)

mfcc_transform = torchaudio.transforms.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=n_mfcc,
    melkwargs={"n_fft": 1024, "hop_length": 256, "n_mels": n_mels},
)

amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)

def pad_or_trim(wav, target_len=CLIP_SAMPLES):
    """Pad hoặc trim audio về đúng độ dài"""
    length = wav.shape[1]
    if length < target_len:
        return F.pad(wav, (0, target_len - length))
    else:
        return wav[:, :target_len]

# ==================== AUGMENTATION ====================
def time_shift(wav, shift_max=0.2):
    """Time shift ±20%"""
    shift_amt = int(random.uniform(-shift_max, shift_max) * wav.shape[1])
    return torch.roll(wav, shifts=shift_amt, dims=1)

def random_gain(wav, low_db=-6, high_db=6):
    """Random gain ±6dB"""
    gain_db = random.uniform(low_db, high_db)
    gain = 10 ** (gain_db / 20)
    return wav * gain

# Load noise segments
noise_segments = []
if os.path.exists(args.noise_dir):
    noise_files = [f for f in os.listdir(args.noise_dir) if f.endswith('.wav')]
    for f in noise_files:
        path = os.path.join(args.noise_dir, f)
        try:
            wav, sr = torchaudio.load(path)
            n = wav.size(1)
            segments = n // SAMPLE_RATE
            for i in range(segments):
                start = i * SAMPLE_RATE
                end = start + SAMPLE_RATE
                noise_segments.append((path, start, end))
        except:
            pass
    print(f"Loaded {len(noise_segments)} noise segments")

def mix_background_noise(wav, snr_low=5, snr_high=15):
    """Mix background noise với SNR 5-15dB"""
    if len(noise_segments) == 0:
        return wav
    
    noise_path, start, end = random.choice(noise_segments)
    noise, sr = torchaudio.load(noise_path)
    noise = noise[:, start:end]
    noise = pad_or_trim(noise, wav.shape[1])
    
    snr = random.uniform(snr_low, snr_high)
    wave_power = wav.norm(p=2)
    noise_power = noise.norm(p=2) + 1e-9
    noise_factor = wave_power / (10 ** (snr / 20) * noise_power)
    
    mixed = wav + noise_factor * noise
    max_val = mixed.abs().max()
    if max_val > 1.0:
        mixed = mixed / max_val
    return mixed

# ==================== DATASET ====================
class WakeWordDataset(Dataset):
    def __init__(self, manifest_path, augment=False):
        with open(manifest_path, 'r') as f:
            self.items = [json.loads(line.strip()) for line in f if line.strip()]
        self.augment = augment
        print(f"Loaded {len(self.items)} samples from {manifest_path}")
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        item = self.items[idx]
        wav, sr = torchaudio.load(item['audio_filepath'])
        wav = wav.mean(dim=0, keepdim=True)  # mono
        wav = pad_or_trim(wav, CLIP_SAMPLES)
        
        # Augmentation
        if self.augment and args.use_augmentation:
            wav = time_shift(wav)
            wav = random_gain(wav)
            if random.random() < 0.5:  # 50% prob
                wav = mix_background_noise(wav)
        
        # MFCC: (T, 40)
        mfcc = mfcc_transform(wav)
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
        mfcc = mfcc.squeeze(0).transpose(0, 1)
        
        # MelSpec: (1, 64, 64)
        mel = mel_transform(wav)
        mel = amp_to_db(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        mel = F.interpolate(mel.unsqueeze(0), size=(64, 64), mode='bilinear', align_corners=False).squeeze(0)
        
        # Label: wake=0, other=1
        label = 0 if item['label'] == 'wake' else 1
        
        return mfcc, mel, torch.tensor(label, dtype=torch.long)

# ==================== MODEL ARCHITECTURE ====================
class CNNBackbone(nn.Module):
    def __init__(self, in_ch=1, base_ch=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32
            
            nn.Conv2d(base_ch, base_ch*2, 3, padding=1),
            nn.BatchNorm2d(base_ch*2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16
            
            nn.Conv2d(base_ch*2, base_ch*4, 3, padding=1),
            nn.BatchNorm2d(base_ch*4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 -> 8
            
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.out_dim = base_ch * 4
    
    def forward(self, x):
        x = self.conv(x)
        return x.view(x.size(0), -1)

class LSTMBackbone(nn.Module):
    def __init__(self, input_dim=40, hidden_dim=64, num_layers=2, bidirectional=True, dropout=0.3):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dim = hidden_dim * (2 if bidirectional else 1)
    
    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        if self.bidirectional:
            return torch.cat([h_n[-2], h_n[-1]], dim=1)
        return h_n[-1]

class FusionClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.cnn_backbone = CNNBackbone(in_ch=1, base_ch=32)
        self.lstm_backbone = LSTMBackbone(input_dim=40, hidden_dim=64, num_layers=2, bidirectional=True, dropout=0.3)
        
        fusion_dim = self.cnn_backbone.out_dim + self.lstm_backbone.out_dim
        
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, mfcc, mel):
        f_cnn = self.cnn_backbone(mel)
        f_lstm = self.lstm_backbone(mfcc)
        fused = torch.cat([f_cnn, f_lstm], dim=1)
        return self.head(fused)

# ==================== TRAINING FUNCTIONS ====================
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    
    for mfcc, mel, labels in loader:
        mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
        
        optimizer.zero_grad()
        logits = model(mfcc, mel)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
    
    return total_loss / total_samples, total_correct / total_samples

def eval_model(model, loader, criterion):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    
    # Per-class accuracy
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    with torch.no_grad():
        for mfcc, mel, labels in loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            
            logits = model(mfcc, mel)
            loss = criterion(logits, labels)
            
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            
            # Per-class stats
            for label, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1
    
    # Calculate per-class accuracy
    class_acc = {}
    for label in class_total:
        class_acc[label] = class_correct[label] / class_total[label] * 100
    
    return total_loss / total_samples, total_correct / total_samples, class_acc

# ==================== MAIN ====================
if __name__ == '__main__':
    print("\n" + "="*60)
    print("SIMPLE CNN+LSTM WAKE WORD CLASSIFIER")
    print("="*60)
    
    # Load datasets
    train_dataset = WakeWordDataset(args.train_manifest, augment=True)
    val_dataset = WakeWordDataset(args.dev_manifest, augment=False)
    test_dataset = WakeWordDataset(args.test_manifest, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Model
    model = FusionClassifier(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Training loop
    best_val_acc = 0.0
    best_model_path = os.path.join(args.output_dir, "best_model.pth")
    
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    
    for epoch in range(1, args.num_epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc, val_class_acc = eval_model(model, val_loader, criterion)
        
        print(f"\nEpoch {epoch}/{args.num_epochs}")
        print(f"  Train: loss={train_loss:.4f}, acc={train_acc:.4f}")
        print(f"  Val:   loss={val_loss:.4f}, acc={val_acc:.4f}")
        print(f"    Wake acc:  {val_class_acc.get(0, 0):.2f}%")
        print(f"    Other acc: {val_class_acc.get(1, 0):.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✓ Saved best model!")
    
    # Final test
    print("\n" + "="*60)
    print("FINAL TEST")
    print("="*60)
    
    model.load_state_dict(torch.load(best_model_path))
    test_loss, test_acc, test_class_acc = eval_model(model, test_loader, criterion)
    
    print(f"\nTest Results:")
    print(f"  Overall acc: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Wake acc:    {test_class_acc.get(0, 0):.2f}%")
    print(f"  Other acc:   {test_class_acc.get(1, 0):.2f}%")
    print(f"\nBest model saved to: {best_model_path}")
    print("="*60)
