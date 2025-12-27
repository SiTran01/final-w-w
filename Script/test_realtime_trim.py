import torch
import torch.nn as nn
import torchaudio.transforms as T
import numpy as np
import pyaudio
import queue
import threading
from scipy.io import wavfile
import io
import time

# ============================================================================
# Model Definitions (same as training)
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
        self.output_dim = hidden_dim * 2
    
    def forward(self, x):
        x = x.transpose(1, 2)
        output, (hidden, cell) = self.lstm(x)
        hidden_fwd = hidden[-2, :, :]
        hidden_bwd = hidden[-1, :, :]
        features = torch.cat([hidden_fwd, hidden_bwd], dim=1)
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

class GatedFusionLSTMCNN(nn.Module):
    """Gated fusion of LSTM and CNN."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.lstm_backbone = LSTMBackbone()
        self.cnn_backbone = CNNBackbone()
        
        lstm_dim = self.lstm_backbone.output_dim
        cnn_dim = 128
        
        self.gate_lstm = nn.Linear(lstm_dim, lstm_dim)
        self.gate_cnn = nn.Linear(cnn_dim, cnn_dim)
        
        fusion_dim = lstm_dim + cnn_dim
        self.fc = nn.Linear(fusion_dim, num_classes)
    
    def forward(self, mfcc, mel):
        lstm_features = self.lstm_backbone(mfcc)
        cnn_features = self.cnn_backbone(mel)
        
        gate_l = torch.sigmoid(self.gate_lstm(lstm_features))
        gate_c = torch.sigmoid(self.gate_cnn(cnn_features))
        
        gated_lstm = lstm_features * gate_l
        gated_cnn = cnn_features * gate_c
        
        fused = torch.cat([gated_lstm, gated_cnn], dim=1)
        logits = self.fc(fused)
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

def process_audio(audio_data):
    """Process audio data and extract features."""
    # Convert to float
    if audio_data.dtype == np.int16:
        audio_data = audio_data.astype(np.float32) / 32768.0
    elif audio_data.dtype == np.int32:
        audio_data = audio_data.astype(np.float32) / 2147483648.0
    
    # Trim silence from beginning and end
    threshold = 0.01
    non_silent = np.abs(audio_data) > threshold
    if non_silent.any():
        start_idx = np.argmax(non_silent)
        end_idx = len(audio_data) - np.argmax(non_silent[::-1])
        audio_data = audio_data[start_idx:end_idx]
    
    # Convert to tensor
    waveform = torch.from_numpy(audio_data).unsqueeze(0).to(device)
    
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
# You can change this to load other models: cnn_model.pth, lstm_model.pth, fusion_model.pth
model = GatedFusionLSTMCNN(num_classes=2)
model.load_state_dict(torch.load('gated_fusion_model.pth', map_location=device))
model.to(device)
model.eval()
print("Model loaded successfully!")

# ============================================================================
# Real-time Audio Capture
# ============================================================================

CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
RECORD_SECONDS = 2  # Record 2 seconds when triggered

def predict_audio(mfcc, mel):
    """Predict wake word from features."""
    with torch.no_grad():
        outputs = model(mfcc, mel)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()
    
    return pred, confidence

# ============================================================================
# Main Loop
# ============================================================================

print("\n" + "="*80)
print("Wake Word Detection - Manual Trigger Mode")
print("="*80)
print("Press 'Q' to record 2 seconds and detect wake word")
print("Press 'ESC' to quit")
print("Model: Gated Fusion LSTM-CNN")
print(f"Labels: 0=wake, 1=other")
print("="*80 + "\n")

import msvcrt

p = pyaudio.PyAudio()

stream = p.open(
    format=FORMAT,
    channels=CHANNELS,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK
)

print("Ready! Press 'Q' to start recording...")

try:
    while True:
        # Check for key press
        if msvcrt.kbhit():
            key = msvcrt.getch()
            
            # ESC key to quit
            if key == b'\x1b':
                print("\nQuitting...")
                break
            
            # Q key to record
            if key.lower() == b'q':
                print("\n[Recording for 2 seconds...]")
                
                # Record audio
                frames = []
                for _ in range(int(RATE / CHUNK * RECORD_SECONDS)):
                    data = stream.read(CHUNK)
                    frames.append(data)
                
                print("[Recording complete. Processing...]")
                
                # Convert to numpy array
                audio_data = b''.join(frames)
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                
                # Process and predict
                mfcc, mel = process_audio(audio_array)
                pred, confidence = predict_audio(mfcc, mel)
                
                # Display result
                label = "WAKE" if pred == 0 else "OTHER"
                timestamp = time.strftime("%H:%M:%S")
                
                if pred == 0:
                    print(f"\n{'='*60}")
                    print(f"[{timestamp}] *** {label} WORD DETECTED! ***")
                    print(f"Confidence: {confidence:.2%}")
                    print(f"{'='*60}\n")
                else:
                    print(f"\n[{timestamp}] Detected: {label} (confidence: {confidence:.2%})\n")
                
                print("Press 'Q' to record again, or 'ESC' to quit...")

except KeyboardInterrupt:
    print("\n\nStopping...")

finally:
    stream.stop_stream()
    stream.close()
    p.terminate()
    print("Stream closed.")
