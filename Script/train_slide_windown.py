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
import numpy as np

# Set random seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Dataset root path
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"

# ============================================================================
# Load dataset from audio folders
# ============================================================================

def load_audio_files_from_folder(folder_path):
    """Load all .wav files from a folder."""
    audio_files = []
    for file in os.listdir(folder_path):
        if file.endswith('.wav'):
            audio_files.append(os.path.join(folder_path, file))
    return audio_files

# Load wake and other samples from folders
wake_folder = os.path.join(DATA_ROOT, 'wake')
other_folder = os.path.join(DATA_ROOT, 'other')

wake_audio_files = load_audio_files_from_folder(wake_folder)
other_audio_files = load_audio_files_from_folder(other_folder)

# Map labels to indices
label_to_idx = {'wake': 0, 'other': 1}

print(f"Wake samples: {len(wake_audio_files)}")
print(f"Other samples: {len(other_audio_files)}")

# Split into train/val/test (70/15/15 split)
def split_data(audio_files, label_idx):
    """Split audio files into train, val, test sets."""
    random.shuffle(audio_files)
    n = len(audio_files)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    
    train_samples = [(filepath, label_idx) for filepath in audio_files[:n_train]]
    val_samples = [(filepath, label_idx) for filepath in audio_files[n_train:n_train+n_val]]
    test_samples = [(filepath, label_idx) for filepath in audio_files[n_train+n_val:]]
    
    return train_samples, val_samples, test_samples

wake_train, wake_val, wake_test = split_data(wake_audio_files, label_to_idx['wake'])
other_train, other_val, other_test = split_data(other_audio_files, label_to_idx['other'])

# Combine datasets
train_data = wake_train + other_train
val_data = wake_val + other_val
test_data = wake_test + other_test

# Shuffle
random.shuffle(train_data)
random.shuffle(val_data)
random.shuffle(test_data)

print(f"\nTraining samples: {len(train_data)} (wake: {len(wake_train)}, other: {len(other_train)})")
print(f"Validation samples: {len(val_data)} (wake: {len(wake_val)}, other: {len(other_val)})")
print(f"Test samples: {len(test_data)} (wake: {len(wake_test)}, other: {len(other_test)})")

# ============================================================================
# Load background noise
# ============================================================================

noise_dir = os.path.join(DATA_ROOT, '_background_noise_')
noise_files = [f for f in os.listdir(noise_dir) if f.endswith('.wav')]
background_noise = []

for nf in noise_files:
    try:
        sr, audio = wavfile.read(os.path.join(noise_dir, nf))
        # Convert to float and normalize
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        # Convert to tensor
        waveform = torch.from_numpy(audio).unsqueeze(0)
        background_noise.append(waveform)
    except Exception as e:
        print(f"Warning: Could not load {nf}: {e}")

print(f"Loaded {len(background_noise)} background noise files")

# ============================================================================
# Audio transforms and preprocessing
# ============================================================================

# Target sample rate and duration
SAMPLE_RATE = 16000
TARGET_LENGTH = 16000  # 1 second

# MelSpectrogram transform (for CNN)
mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=512,
    hop_length=160,
    n_mels=64
)

# MFCC transform (for LSTM)
mfcc_transform = T.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=40,
    melkwargs={
        'n_fft': 512,
        'hop_length': 160,
        'n_mels': 64
    }
)

def pad_or_trim(waveform, target_length=TARGET_LENGTH):
    """Pad or trim waveform to target length."""
    current_length = waveform.size(1)
    if current_length < target_length:
        # Pad
        pad_amount = target_length - current_length
        waveform = F.pad(waveform, (0, pad_amount))
    elif current_length > target_length:
        # Trim
        waveform = waveform[:, :target_length]
    return waveform

# ============================================================================
# Data augmentation functions
# ============================================================================

def time_shift(waveform, shift_limit=0.2):
    """Randomly shift waveform in time."""
    shift_amt = int(random.uniform(-shift_limit, shift_limit) * waveform.size(1))
    return torch.roll(waveform, shifts=shift_amt, dims=1)

def random_gain(waveform, min_gain_db=-6, max_gain_db=6):
    """Apply random gain to waveform."""
    gain_db = random.uniform(min_gain_db, max_gain_db)
    gain = 10 ** (gain_db / 20.0)
    return waveform * gain

def mix_background_noise(waveform, noise_list, snr_db_range=(5, 15)):
    """Mix background noise with waveform."""
    if not noise_list or random.random() > 0.8:  # 80% chance of adding noise
        return waveform
    
    noise = random.choice(noise_list)
    target_length = waveform.size(1)
    
    if noise.size(1) < target_length:
        # Repeat noise if it's shorter
        repeats = (target_length // noise.size(1)) + 1
        noise = noise.repeat(1, repeats)
    
    # Random crop from noise
    start_idx = random.randint(0, noise.size(1) - target_length)
    noise = noise[:, start_idx:start_idx+target_length]
    
    # Calculate SNR and mix
    snr_db = random.uniform(*snr_db_range)
    signal_power = (waveform ** 2).mean()
    noise_power = (noise ** 2).mean()
    
    snr_linear = 10 ** (snr_db / 10.0)
    scale = torch.sqrt(signal_power / (snr_linear * noise_power + 1e-10))
    
    return waveform + scale * noise

def random_position_in_window(waveform, target_length=TARGET_LENGTH):
    """
    Simulate streaming: Place wake word at random position in 1s window.
    This helps model learn to detect wake word anywhere in the chunk,
    not just perfectly centered.
    """
    current_length = waveform.size(1)
    
    if current_length >= target_length:
        # Audio longer than 1s, random crop
        start = random.randint(0, current_length - target_length)
        return waveform[:, start:start+target_length]
    
    # Audio shorter than 1s, pad with silence at random position
    pad_total = target_length - current_length
    
    # Randomly decide where to place the audio (start, middle, or end)
    position = random.choice(['start', 'middle', 'end', 'random'])
    
    if position == 'start':
        # Wake word at beginning: [seven----silence----]
        return F.pad(waveform, (0, pad_total))
    elif position == 'end':
        # Wake word at end: [----silence----seven]
        return F.pad(waveform, (pad_total, 0))
    elif position == 'middle':
        # Wake word in middle: [--silence-seven-silence--]
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return F.pad(waveform, (pad_left, pad_right))
    else:  # random
        # Wake word at random position
        pad_left = random.randint(0, pad_total)
        pad_right = pad_total - pad_left
        return F.pad(waveform, (pad_left, pad_right))

# ============================================================================
# Dataset class
# ============================================================================

class WakeWordDataset(Dataset):
    def __init__(self, data_list, augment=False):
        """
        Args:
            data_list: List of (audio_path, label) tuples
            augment: Whether to apply data augmentation
        """
        self.data = data_list
        self.augment = augment
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        audio_path, label = self.data[idx]
        
        # Load audio using scipy
        sr, audio = wavfile.read(audio_path)
        
        # Convert to float and normalize
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        
        # Convert to tensor and add channel dimension
        waveform = torch.from_numpy(audio).unsqueeze(0)
        
        # Convert to mono if stereo
        if len(audio.shape) > 1 and audio.shape[1] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Resample if necessary
        if sr != SAMPLE_RATE:
            resampler = T.Resample(sr, SAMPLE_RATE)
            waveform = resampler(waveform)
        
        # Apply augmentation if training
        if self.augment:
            # CRITICAL: Random position simulates streaming detection
            waveform = random_position_in_window(waveform, TARGET_LENGTH)
            waveform = time_shift(waveform)
            waveform = random_gain(waveform)
            waveform = mix_background_noise(waveform, background_noise)
        else:
            # For validation/test, just pad/trim normally
            waveform = pad_or_trim(waveform, TARGET_LENGTH)
        
        # Generate MFCC and MelSpectrogram features
        mfcc = mfcc_transform(waveform).squeeze(0)  # (n_mfcc, time)
        mel = mel_transform(waveform).squeeze(0)    # (n_mels, time)
        
        # Normalize
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-10)
        mel = (mel - mel.mean()) / (mel.std() + 1e-10)
        
        return mfcc, mel, label

# ============================================================================
# Create DataLoaders
# ============================================================================

BATCH_SIZE = 64

train_dataset = WakeWordDataset(train_data, augment=True)
val_dataset = WakeWordDataset(val_data, augment=False)
test_dataset = WakeWordDataset(test_data, augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"\nTrain batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")

# ============================================================================
# Model Architectures
# ============================================================================

class CNNBackbone(nn.Module):
    """CNN backbone for processing MelSpectrogram."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
    
    def forward(self, x):
        # x: (batch, n_mels, time)
        x = x.unsqueeze(1)  # (batch, 1, n_mels, time)
        
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)  # (batch, 128)
        return x

class CNNClassifier(nn.Module):
    """CNN-based classifier."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = CNNBackbone()
        self.fc = nn.Linear(128, num_classes)
    
    def forward(self, mel):
        features = self.backbone(mel)
        logits = self.fc(features)
        return logits

class LSTMBackbone(nn.Module):
    """LSTM backbone for processing MFCC."""
    def __init__(self, input_dim=40, hidden_dim=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            bidirectional=True
        )
        self.output_dim = hidden_dim * 2  # bidirectional
    
    def forward(self, x):
        # x: (batch, n_mfcc, time)
        x = x.transpose(1, 2)  # (batch, time, n_mfcc)
        
        output, (hidden, cell) = self.lstm(x)
        
        # Concatenate last forward and backward hidden states
        hidden_fwd = hidden[-2, :, :]
        hidden_bwd = hidden[-1, :, :]
        features = torch.cat([hidden_fwd, hidden_bwd], dim=1)  # (batch, hidden_dim*2)
        return features

class LSTMClassifier(nn.Module):
    """LSTM-based classifier."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = LSTMBackbone()
        self.fc = nn.Linear(self.backbone.output_dim, num_classes)
    
    def forward(self, mfcc):
        features = self.backbone(mfcc)
        logits = self.fc(features)
        return logits

class FusionLSTMCNN(nn.Module):
    """Feature-level fusion of LSTM and CNN."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.lstm_backbone = LSTMBackbone()
        self.cnn_backbone = CNNBackbone()
        
        fusion_dim = self.lstm_backbone.output_dim + 128  # LSTM + CNN
        self.fc = nn.Linear(fusion_dim, num_classes)
    
    def forward(self, mfcc, mel):
        lstm_features = self.lstm_backbone(mfcc)
        cnn_features = self.cnn_backbone(mel)
        
        fused = torch.cat([lstm_features, cnn_features], dim=1)
        logits = self.fc(fused)
        return logits

class GatedFusionLSTMCNN(nn.Module):
    """Gated fusion of LSTM and CNN with dropout for regularization."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.lstm_backbone = LSTMBackbone()
        self.cnn_backbone = CNNBackbone()
        
        lstm_dim = self.lstm_backbone.output_dim
        cnn_dim = 128
        
        # Gating mechanism
        self.gate_lstm = nn.Linear(lstm_dim, lstm_dim)
        self.gate_cnn = nn.Linear(cnn_dim, cnn_dim)
        
        fusion_dim = lstm_dim + cnn_dim
        # Add dropout for better generalization (reduce false positives)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(fusion_dim, num_classes)
    
    def forward(self, mfcc, mel):
        lstm_features = self.lstm_backbone(mfcc)
        cnn_features = self.cnn_backbone(mel)
        
        # Apply gating
        gate_l = torch.sigmoid(self.gate_lstm(lstm_features))
        gate_c = torch.sigmoid(self.gate_cnn(cnn_features))
        
        gated_lstm = lstm_features * gate_l
        gated_cnn = cnn_features * gate_c
        
        fused = torch.cat([gated_lstm, gated_cnn], dim=1)
        fused = self.dropout(fused)  # Apply dropout before final layer
        logits = self.fc(fused)
        return logits

# ============================================================================
# Training and Evaluation Functions
# ============================================================================

def train_epoch_cnn(model, loader, optimizer, criterion):
    """Train CNN model for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for mfcc, mel, labels in loader:
        mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(mel)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

def eval_cnn(model, loader, criterion):
    """Evaluate CNN model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for mfcc, mel, labels in loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            
            outputs = model(mel)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

def train_epoch_lstm(model, loader, optimizer, criterion):
    """Train LSTM model for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for mfcc, mel, labels in loader:
        mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(mfcc)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

def eval_lstm(model, loader, criterion):
    """Evaluate LSTM model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for mfcc, mel, labels in loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            
            outputs = model(mfcc)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

def train_epoch_fusion(model, loader, optimizer, criterion):
    """Train fusion model for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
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
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

def eval_fusion(model, loader, criterion):
    """Evaluate fusion model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for mfcc, mel, labels in loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            
            outputs = model(mfcc, mel)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

# ============================================================================
# Train CNN Model
# ============================================================================

print("\n" + "="*80)
print("Training CNN Model")
print("="*80)

cnn_model = CNNClassifier(num_classes=2).to(device)
cnn_optimizer = torch.optim.Adam(cnn_model.parameters(), lr=0.001)
cnn_criterion = nn.CrossEntropyLoss()

cnn_train_losses, cnn_train_accs = [], []
cnn_val_losses, cnn_val_accs = [], []

NUM_EPOCHS_CNN = 15
best_cnn_val_acc = 0.0
patience_cnn = 5  # Early stopping: dừng nếu val không cải thiện sau 5 epochs
patience_counter_cnn = 0

for epoch in range(NUM_EPOCHS_CNN):
    train_loss, train_acc = train_epoch_cnn(cnn_model, train_loader, cnn_optimizer, cnn_criterion)
    val_loss, val_acc = eval_cnn(cnn_model, val_loader, cnn_criterion)
    
    cnn_train_losses.append(train_loss)
    cnn_train_accs.append(train_acc)
    cnn_val_losses.append(val_loss)
    cnn_val_accs.append(val_acc)
    
    print(f"Epoch {epoch+1}/{NUM_EPOCHS_CNN} - "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Early stopping
    if val_acc > best_cnn_val_acc:
        best_cnn_val_acc = val_acc
        patience_counter_cnn = 0
        print(f"  → New best validation accuracy!")
    else:
        patience_counter_cnn += 1
        print(f"  → No improvement ({patience_counter_cnn}/{patience_cnn})")
        if patience_counter_cnn >= patience_cnn:
            print(f"\n⚠️ Early stopping triggered! No improvement for {patience_cnn} epochs.")
            break

# Evaluate on test set
cnn_test_loss, cnn_test_acc = eval_cnn(cnn_model, test_loader, cnn_criterion)
print(f"\nCNN Test Accuracy: {cnn_test_acc:.2f}%")

# Save model
model_dir = os.path.join(DATA_ROOT, '..', 'models')
os.makedirs(model_dir, exist_ok=True)
torch.save(cnn_model.state_dict(), os.path.join(model_dir, 'cnn_model.pth'))
print(f"Model saved to: {os.path.join(model_dir, 'cnn_model.pth')}")

# ============================================================================
# Train LSTM Model
# ============================================================================

print("\n" + "="*80)
print("Training LSTM Model")
print("="*80)

lstm_model = LSTMClassifier(num_classes=2).to(device)
lstm_optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.001)
lstm_criterion = nn.CrossEntropyLoss()

lstm_train_losses, lstm_train_accs = [], []
lstm_val_losses, lstm_val_accs = [], []

NUM_EPOCHS_LSTM = 15
best_lstm_val_acc = 0.0
patience_lstm = 5
patience_counter_lstm = 0

for epoch in range(NUM_EPOCHS_LSTM):
    train_loss, train_acc = train_epoch_lstm(lstm_model, train_loader, lstm_optimizer, lstm_criterion)
    val_loss, val_acc = eval_lstm(lstm_model, val_loader, lstm_criterion)
    
    lstm_train_losses.append(train_loss)
    lstm_train_accs.append(train_acc)
    lstm_val_losses.append(val_loss)
    lstm_val_accs.append(val_acc)
    
    print(f"Epoch {epoch+1}/{NUM_EPOCHS_LSTM} - "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    if val_acc > best_lstm_val_acc:
        best_lstm_val_acc = val_acc
        patience_counter_lstm = 0
        print(f"  → New best validation accuracy!")
    else:
        patience_counter_lstm += 1
        print(f"  → No improvement ({patience_counter_lstm}/{patience_lstm})")
        if patience_counter_lstm >= patience_lstm:
            print(f"\n⚠️ Early stopping triggered! No improvement for {patience_lstm} epochs.")
            break

# Evaluate on test set
lstm_test_loss, lstm_test_acc = eval_lstm(lstm_model, test_loader, lstm_criterion)
print(f"\nLSTM Test Accuracy: {lstm_test_acc:.2f}%")

# Save model
os.makedirs(model_dir, exist_ok=True)
torch.save(lstm_model.state_dict(), os.path.join(model_dir, 'lstm_model.pth'))
print(f"Model saved to: {os.path.join(model_dir, 'lstm_model.pth')}")

# ============================================================================
# Train Feature-level Fusion Model
# ============================================================================

print("\n" + "="*80)
print("Training Feature-level Fusion Model")
print("="*80)

fusion_model = FusionLSTMCNN(num_classes=2).to(device)
fusion_optimizer = torch.optim.Adam(fusion_model.parameters(), lr=0.001)
fusion_criterion = nn.CrossEntropyLoss()

fusion_train_losses, fusion_train_accs = [], []
fusion_val_losses, fusion_val_accs = [], []

NUM_EPOCHS_FUSION = 15
best_fusion_val_acc = 0.0
patience_fusion = 5
patience_counter_fusion = 0

for epoch in range(NUM_EPOCHS_FUSION):
    train_loss, train_acc = train_epoch_fusion(fusion_model, train_loader, fusion_optimizer, fusion_criterion)
    val_loss, val_acc = eval_fusion(fusion_model, val_loader, fusion_criterion)
    
    fusion_train_losses.append(train_loss)
    fusion_train_accs.append(train_acc)
    fusion_val_losses.append(val_loss)
    fusion_val_accs.append(val_acc)
    
    print(f"Epoch {epoch+1}/{NUM_EPOCHS_FUSION} - "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    if val_acc > best_fusion_val_acc:
        best_fusion_val_acc = val_acc
        patience_counter_fusion = 0
        print(f"  → New best validation accuracy!")
    else:
        patience_counter_fusion += 1
        print(f"  → No improvement ({patience_counter_fusion}/{patience_fusion})")
        if patience_counter_fusion >= patience_fusion:
            print(f"\n⚠️ Early stopping triggered! No improvement for {patience_fusion} epochs.")
            break

# Evaluate on test set
fusion_test_loss, fusion_test_acc = eval_fusion(fusion_model, test_loader, fusion_criterion)
print(f"\nFeature Fusion Test Accuracy: {fusion_test_acc:.2f}%")

# Save model
os.makedirs(model_dir, exist_ok=True)
torch.save(fusion_model.state_dict(), os.path.join(model_dir, 'fusion_model.pth'))
print(f"Model saved to: {os.path.join(model_dir, 'fusion_model.pth')}")

# ============================================================================
# Train Gated Fusion Model
# ============================================================================

print("\n" + "="*80)
print("Training Gated Fusion Model")
print("="*80)

gated_fusion_model = GatedFusionLSTMCNN(num_classes=2).to(device)
# Add weight decay for L2 regularization to reduce overfitting
gated_fusion_optimizer = torch.optim.Adam(gated_fusion_model.parameters(), lr=0.001, weight_decay=1e-4)
# Class weights: penalize false positives more (wake=1.0, other=2.0)
# This makes model more careful about predicting 'wake' when it's actually 'other'
class_weights = torch.tensor([1.0, 2.0]).to(device)
gated_fusion_criterion = nn.CrossEntropyLoss(weight=class_weights)

gated_fusion_train_losses, gated_fusion_train_accs = [], []
gated_fusion_val_losses, gated_fusion_val_accs = [], []

NUM_EPOCHS_GATED = 15
best_gated_val_acc = 0.0
patience_gated = 5
patience_counter_gated = 0

for epoch in range(NUM_EPOCHS_GATED):
    train_loss, train_acc = train_epoch_fusion(gated_fusion_model, train_loader, gated_fusion_optimizer, gated_fusion_criterion)
    val_loss, val_acc = eval_fusion(gated_fusion_model, val_loader, gated_fusion_criterion)
    
    gated_fusion_train_losses.append(train_loss)
    gated_fusion_train_accs.append(train_acc)
    gated_fusion_val_losses.append(val_loss)
    gated_fusion_val_accs.append(val_acc)
    
    print(f"Epoch {epoch+1}/{NUM_EPOCHS_GATED} - "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    if val_acc > best_gated_val_acc:
        best_gated_val_acc = val_acc
        patience_counter_gated = 0
        print(f"  → New best validation accuracy!")
    else:
        patience_counter_gated += 1
        print(f"  → No improvement ({patience_counter_gated}/{patience_gated})")
        if patience_counter_gated >= patience_gated:
            print(f"\n⚠️ Early stopping triggered! No improvement for {patience_gated} epochs.")
            break

# Evaluate on test set
gated_fusion_test_loss, gated_fusion_test_acc = eval_fusion(gated_fusion_model, test_loader, gated_fusion_criterion)
print(f"\nGated Fusion Test Accuracy: {gated_fusion_test_acc:.2f}%")

# ============================================================================
# Confusion Matrix Analysis - CRITICAL for debugging false positives
# ============================================================================
print("\n" + "="*80)
print("Gated Fusion - Confusion Matrix on Test Set")
print("="*80)

gated_fusion_model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for mfcc, mel, labels in test_loader:
        mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
        outputs = gated_fusion_model(mfcc, mel)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Compute confusion matrix manually
cm = [[0, 0], [0, 0]]
for true_label, pred_label in zip(all_labels, all_preds):
    cm[true_label][pred_label] += 1

print("\nConfusion Matrix:")
print("                Predicted Wake    Predicted Other")
print(f"Actual Wake         {cm[0][0]:6d}            {cm[0][1]:6d}")
print(f"Actual Other        {cm[1][0]:6d}            {cm[1][1]:6d}")

# Calculate per-class metrics
wake_tp = cm[0][0]  # True Positive
wake_fn = cm[0][1]  # False Negative (missed wake)
other_fp = cm[1][0]  # False Positive (other detected as wake) - THIS IS THE PROBLEM!
other_tn = cm[1][1]  # True Negative

wake_precision = wake_tp / (wake_tp + other_fp) if (wake_tp + other_fp) > 0 else 0
wake_recall = wake_tp / (wake_tp + wake_fn) if (wake_tp + wake_fn) > 0 else 0
other_precision = other_tn / (other_tn + wake_fn) if (other_tn + wake_fn) > 0 else 0
other_recall = other_tn / (other_tn + other_fp) if (other_tn + other_fp) > 0 else 0

print(f"\n📊 Per-Class Performance:")
print(f"\nWake Class:")
print(f"  Precision: {wake_precision:.2%} (when model says 'wake', how often is it correct?)")
print(f"  Recall:    {wake_recall:.2%} (of all actual wakes, how many did we detect?)")
print(f"\nOther Class:")
print(f"  Precision: {other_precision:.2%} (when model says 'other', how often is it correct?)")
print(f"  Recall:    {other_recall:.2%} (of all actual others, how many did we correctly reject?)")

false_positive_rate = other_fp / (other_fp + other_tn) if (other_fp + other_tn) > 0 else 0
print(f"\n🚨 FALSE POSITIVE RATE: {false_positive_rate:.2%}")
print(f"   (This is how often 'other' sounds are wrongly detected as wake word)")
print(f"   Target: < 5% for good performance")

if false_positive_rate > 0.10:
    print(f"\n⚠️  WARNING: High false positive rate ({false_positive_rate:.2%})!")
    print("   Recommendations:")
    print("   1. Add more diverse 'other' samples (similar-sounding words)")
    print("   2. Increase class weight for 'other' class (currently 2.0)")
    print("   3. Increase confidence threshold at inference time")

# Save model to models/ directory
model_dir = os.path.join(DATA_ROOT, '..', 'models')
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir, 'gated_fusion_model.pth')
torch.save(gated_fusion_model.state_dict(), model_path)
print(f"\n✅ Gated Fusion model saved to: {model_path}")
print(f"   Test Accuracy: {gated_fusion_test_acc:.2f}%")
print(f"   False Positive Rate: {false_positive_rate:.2%}")

# ============================================================================
# Decision-level Fusion (Ensemble)
# ============================================================================

print("\n" + "="*80)
print("Decision-level Fusion (Ensemble)")
print("="*80)

def eval_decision_fusion(cnn_model, lstm_model, loader, alpha=0.5):
    """Evaluate decision-level fusion with weighted probabilities."""
    cnn_model.eval()
    lstm_model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for mfcc, mel, labels in loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            
            cnn_logits = cnn_model(mel)
            lstm_logits = lstm_model(mfcc)
            
            cnn_probs = F.softmax(cnn_logits, dim=1)
            lstm_probs = F.softmax(lstm_logits, dim=1)
            
            # Weighted combination
            combined_probs = alpha * cnn_probs + (1 - alpha) * lstm_probs
            
            _, predicted = combined_probs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100. * correct / total
    return accuracy

# Search for best alpha on validation set
print("Searching for optimal alpha...")
best_alpha = 0.5
best_val_acc = 0

for alpha in np.arange(0.0, 1.1, 0.1):
    val_acc = eval_decision_fusion(cnn_model, lstm_model, val_loader, alpha)
    print(f"Alpha: {alpha:.1f}, Val Acc: {val_acc:.2f}%")
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_alpha = alpha

print(f"\nBest alpha: {best_alpha:.1f}, Best Val Acc: {best_val_acc:.2f}%")

# Evaluate on test set with best alpha
decision_fusion_test_acc = eval_decision_fusion(cnn_model, lstm_model, test_loader, best_alpha)
print(f"Decision Fusion Test Accuracy (alpha={best_alpha:.1f}): {decision_fusion_test_acc:.2f}%")

# ============================================================================
# Results Summary
# ============================================================================

print("\n" + "="*80)
print("RESULTS SUMMARY")
print("="*80)
print(f"CNN Test Accuracy: {cnn_test_acc:.2f}%")
print(f"LSTM Test Accuracy: {lstm_test_acc:.2f}%")
print(f"Feature Fusion Test Accuracy: {fusion_test_acc:.2f}%")
print(f"Gated Fusion Test Accuracy: {gated_fusion_test_acc:.2f}%")
print(f"Decision Fusion Test Accuracy (alpha={best_alpha:.1f}): {decision_fusion_test_acc:.2f}%")

# ============================================================================
# Visualization
# ============================================================================

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# CNN Training curves
axes[0, 0].plot(cnn_train_accs, label='Train')
axes[0, 0].plot(cnn_val_accs, label='Val')
axes[0, 0].set_title('CNN Accuracy')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Accuracy (%)')
axes[0, 0].legend()
axes[0, 0].grid(True)

# LSTM Training curves
axes[0, 1].plot(lstm_train_accs, label='Train')
axes[0, 1].plot(lstm_val_accs, label='Val')
axes[0, 1].set_title('LSTM Accuracy')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy (%)')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Fusion Training curves
axes[1, 0].plot(fusion_train_accs, label='Feature Fusion Train')
axes[1, 0].plot(fusion_val_accs, label='Feature Fusion Val')
axes[1, 0].plot(gated_fusion_train_accs, label='Gated Fusion Train', linestyle='--')
axes[1, 0].plot(gated_fusion_val_accs, label='Gated Fusion Val', linestyle='--')
axes[1, 0].set_title('Fusion Models Accuracy')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Accuracy (%)')
axes[1, 0].legend()
axes[1, 0].grid(True)

# Test Results Comparison
models = ['CNN', 'LSTM', 'Feature\nFusion', 'Gated\nFusion', f'Decision\nFusion\n(α={best_alpha:.1f})']
test_accs = [cnn_test_acc, lstm_test_acc, fusion_test_acc, gated_fusion_test_acc, decision_fusion_test_acc]
axes[1, 1].bar(models, test_accs, color=['blue', 'green', 'orange', 'red', 'purple'])
axes[1, 1].set_title('Test Accuracy Comparison')
axes[1, 1].set_ylabel('Accuracy (%)')
axes[1, 1].set_ylim([0, 100])
axes[1, 1].grid(True, axis='y')

# Add value labels on bars
for i, v in enumerate(test_accs):
    axes[1, 1].text(i, v + 1, f'{v:.2f}%', ha='center', va='bottom')

plt.tight_layout()
results_path = os.path.join(DATA_ROOT, '..', 'models', 'training_results.png')
plt.savefig(results_path, dpi=300, bbox_inches='tight')
print(f"\nTraining curves saved to: {results_path}")

print("\n" + "="*80)
print("Training Complete!")
print("="*80)
