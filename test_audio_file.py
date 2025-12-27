import torch
import torch.nn as nn
import torchaudio.transforms as T
import numpy as np
from scipy.io import wavfile
import os
import sys

# ============================================================================
# Model Definitions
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
        x = x.unsqueeze(1)
        
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        return x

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
        self.output_dim = hidden_dim * 2
    
    def forward(self, x):
        x = x.transpose(1, 2)
        output, (hidden, cell) = self.lstm(x)
        hidden_fwd = hidden[-2, :, :]
        hidden_bwd = hidden[-1, :, :]
        features = torch.cat([hidden_fwd, hidden_bwd], dim=1)
        return features

class GatedFusionLSTMCNN(nn.Module):
    """Gated fusion of LSTM and CNN with optional regression head."""
    def __init__(self, num_classes=2, use_regression=False):
        super().__init__()
        self.lstm_backbone = LSTMBackbone()
        self.cnn_backbone = CNNBackbone()
        self.use_regression = use_regression
        
        lstm_dim = self.lstm_backbone.output_dim
        cnn_dim = 128
        
        self.gate_lstm = nn.Linear(lstm_dim, lstm_dim)
        self.gate_cnn = nn.Linear(cnn_dim, cnn_dim)
        
        fusion_dim = lstm_dim + cnn_dim
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(fusion_dim, num_classes)
        
        # Regression head for start/end detection
        if use_regression:
            self.regression_head = nn.Sequential(
                nn.Linear(fusion_dim, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 2)
            )
    
    def forward(self, mfcc, mel):
        lstm_features = self.lstm_backbone(mfcc)
        cnn_features = self.cnn_backbone(mel)
        
        gate_l = torch.sigmoid(self.gate_lstm(lstm_features))
        gate_c = torch.sigmoid(self.gate_cnn(cnn_features))
        
        gated_lstm = lstm_features * gate_l
        gated_cnn = cnn_features * gate_c
        
        fused = torch.cat([gated_lstm, gated_cnn], dim=1)
        fused_dropout = self.dropout(fused)
        logits = self.fc(fused_dropout)
        
        if self.use_regression:
            offsets = self.regression_head(fused)
            return logits, offsets
        else:
            return logits

# ============================================================================
# Audio Processing
# ============================================================================

SAMPLE_RATE = 16000
TARGET_LENGTH = 16000  # 1 second
N_MFCC = 40
N_MELS = 64

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Transforms
mfcc_transform = T.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=N_MFCC,
    melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}
).to(device)

mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=400,
    hop_length=160,
    n_mels=N_MELS
).to(device)

def process_audio_file(audio_path):
    """Load and process audio file."""
    # Load audio using scipy
    sr, audio = wavfile.read(audio_path)
    
    # Convert to float and normalize
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    
    # Convert to tensor
    waveform = torch.from_numpy(audio).unsqueeze(0).to(device)
    
    # Convert to mono if stereo
    if len(audio.shape) > 1 and audio.shape[1] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # Resample if necessary
    if sr != SAMPLE_RATE:
        resampler = T.Resample(sr, SAMPLE_RATE).to(device)
        waveform = resampler(waveform)
    
    # Pad or trim to target length
    if waveform.size(1) < TARGET_LENGTH:
        pad_length = TARGET_LENGTH - waveform.size(1)
        waveform = torch.nn.functional.pad(waveform, (0, pad_length))
    else:
        waveform = waveform[:, :TARGET_LENGTH]
    
    # Generate features
    mfcc = mfcc_transform(waveform).squeeze(0)
    mel = mel_transform(waveform).squeeze(0)
    
    # Normalize
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-10)
    mel = (mel - mel.mean()) / (mel.std() + 1e-10)
    
    return mfcc.unsqueeze(0), mel.unsqueeze(0)

# ============================================================================
# Load Model
# ============================================================================

print("Loading model...")
# Try to load best model, fallback to others if not found
model_paths = [
    'gated_fusion_regression_model.pth',
    'best_regression_model.pth',
    'gated_fusion_model.pth',
    'best_model.pth',
    'fusion_model.pth'
]

model = None
for model_path in model_paths:
    try:
        print(f"Trying to load: {model_path}")
        # Check if it's regression model
        use_reg = 'regression' in model_path.lower()
        model = GatedFusionLSTMCNN(num_classes=2, use_regression=use_reg)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        print(f"✓ Model loaded successfully: {model_path}")
        if use_reg:
            print("  Model has regression head for timing prediction\n")
        else:
            print("  Model is classification-only (no timing prediction)\n")
        break
    except Exception as e:
        continue

if model is None:
    print("ERROR: No model found!")
    print("Available models to try:", model_paths)
    exit(1)

# ============================================================================
# Test Audio Files
# ============================================================================

def test_audio_file(audio_path):
    """Test a single audio file."""
    if not os.path.exists(audio_path):
        print(f"Error: File not found: {audio_path}")
        return
    
    print(f"Testing: {os.path.basename(audio_path)}")
    
    try:
        # Process audio
        mfcc, mel = process_audio_file(audio_path)
        
        # Predict
        with torch.no_grad():
            outputs = model(mfcc, mel)
            
            # Handle both regression and non-regression models
            if isinstance(outputs, tuple):
                logits, offsets = outputs
            else:
                logits = outputs
                offsets = None
            
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred].item()
        
        # Display result
        label = "WAKE" if pred == 0 else "OTHER"
        
        print(f"  Result: {label}")
        print(f"  Confidence: {confidence:.2%}")
        print(f"  Probabilities: WAKE={probs[0][0]:.2%}, OTHER={probs[0][1]:.2%}")
        
        # Show timing if regression head available
        if offsets is not None:
            start_ms = offsets[0][0].item() * 1000
            end_ms = offsets[0][1].item() * 1000
            duration_ms = end_ms - start_ms
            print(f"  Timing: Start={start_ms:.0f}ms, End={end_ms:.0f}ms, Duration={duration_ms:.0f}ms")
        
        if pred == 0 and confidence > 0.7:
            print(f"  ✓ WAKE WORD DETECTED!")
        
        print()
        
    except Exception as e:
        print(f"  Error processing file: {e}\n")

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("Wake Word Detection - Audio File Testing")
    print("="*80)
    print("Model: Gated Fusion LSTM-CNN")
    print("Labels: 0=wake, 1=other")
    print("="*80 + "\n")
    
    if len(sys.argv) > 1:
        # Test files provided as arguments
        for audio_path in sys.argv[1:]:
            test_audio_file(audio_path)
    else:
        # Test sample files from dataset
        print("No audio file provided. Testing samples from dataset...\n")
        
        wake_dir = r"d:\CODEs\DATN\new-traning\datasets\wake"
        other_dir = r"d:\CODEs\DATN\new-traning\datasets\other"
        
        # Test 5 wake samples
        print("--- Testing WAKE samples ---")
        wake_files = [f for f in os.listdir(wake_dir) if f.endswith('.wav')][:5]
        for filename in wake_files:
            test_audio_file(os.path.join(wake_dir, filename))
        
        # Test 5 other samples
        print("--- Testing OTHER samples ---")
        other_files = [f for f in os.listdir(other_dir) if f.endswith('.wav')][:5]
        for filename in other_files:
            test_audio_file(os.path.join(other_dir, filename))
        
        print("\nUsage: python test_audio_file.py <audio_file1.wav> <audio_file2.wav> ...")
