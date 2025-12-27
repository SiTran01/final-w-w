"""
Compare performance of different wake word detection models.
Tests CNN, LSTM, Fusion, and Gated Fusion models on the same test set.
"""

import torch
import torch.nn as nn
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import time
from typing import List, Tuple
import json

# ============================================================================
# Model Architectures (same as training)
# ============================================================================

class CNNBackbone(nn.Module):
    """CNN backbone for processing Mel spectrogram."""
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
        self.output_dim = 128
    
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

class CNNClassifier(nn.Module):
    """CNN-only classifier."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = CNNBackbone()
        self.fc = nn.Linear(self.backbone.output_dim, num_classes)
    
    def forward(self, mel):
        features = self.backbone(mel)
        logits = self.fc(features)
        return logits

class LSTMClassifier(nn.Module):
    """LSTM-only classifier."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = LSTMBackbone()
        self.fc = nn.Linear(self.backbone.output_dim, num_classes)
    
    def forward(self, mfcc):
        features = self.backbone(mfcc)
        logits = self.fc(features)
        return logits

class FusionModel(nn.Module):
    """Simple concatenation fusion of CNN and LSTM."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.cnn_backbone = CNNBackbone()
        self.lstm_backbone = LSTMBackbone()
        
        fusion_dim = self.cnn_backbone.output_dim + self.lstm_backbone.output_dim
        self.fc = nn.Linear(fusion_dim, num_classes)
    
    def forward(self, mfcc, mel):
        cnn_features = self.cnn_backbone(mel)
        lstm_features = self.lstm_backbone(mfcc)
        fused = torch.cat([cnn_features, lstm_features], dim=1)
        logits = self.fc(fused)
        return logits

class GatedFusionLSTMCNN(nn.Module):
    """Gated fusion with optional regression head."""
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
# Dataset and Audio Processing
# ============================================================================

SAMPLE_RATE = 16000
TARGET_LENGTH = 16000
N_MFCC = 40
N_MELS = 64

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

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

class WakeWordDataset(Dataset):
    """Dataset for wake word detection."""
    def __init__(self, wake_dir: Path, other_dir: Path):
        self.samples = []
        
        # Load wake samples
        if wake_dir.exists():
            for audio_file in wake_dir.glob('*.wav'):
                self.samples.append((str(audio_file), 0))
        
        # Load other samples
        if other_dir.exists():
            for audio_file in other_dir.glob('*.wav'):
                self.samples.append((str(audio_file), 1))
        
        print(f"Loaded {len([s for s in self.samples if s[1] == 0])} wake samples")
        print(f"Loaded {len([s for s in self.samples if s[1] == 1])} other samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        audio_path, label = self.samples[idx]
        
        # Load audio
        import soundfile as sf
        audio_data, sr = sf.read(audio_path)
        
        # Convert to float32
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_data = audio_data.astype(np.float32) / 2147483648.0
        
        # Convert to tensor
        waveform = torch.from_numpy(audio_data).float().to(device)
        
        # Pad or trim
        if waveform.size(0) < TARGET_LENGTH:
            pad_length = TARGET_LENGTH - waveform.size(0)
            waveform = torch.nn.functional.pad(waveform, (0, pad_length))
        else:
            waveform = waveform[:TARGET_LENGTH]
        
        waveform = waveform.unsqueeze(0)
        
        # Extract features
        mfcc = mfcc_transform(waveform).squeeze(0)
        mel = mel_transform(waveform).squeeze(0)
        
        # Normalize
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-10)
        mel = (mel - mel.mean()) / (mel.std() + 1e-10)
        
        return mfcc, mel, label

def load_test_data(batch_size=32):
    """Load test dataset."""
    wake_dir = Path('datasets/wake')
    other_dir = Path('datasets/other')
    
    if not wake_dir.exists() or not other_dir.exists():
        print("ERROR: Test data not found!")
        print(f"Please ensure datasets/wake and datasets/other exist")
        return None
    
    dataset = WakeWordDataset(wake_dir, other_dir)
    
    # Use 15% as test set
    test_size = int(len(dataset) * 0.15)
    train_size = len(dataset) - test_size
    _, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader

# ============================================================================
# Model Evaluation
# ============================================================================

def evaluate_model(model, test_loader, model_name: str, model_type: str, use_regression: bool = False):
    """Evaluate a single model on test set."""
    model.eval()
    correct = 0
    total = 0
    inference_times = []
    
    with torch.no_grad():
        for mfcc, mel, labels in test_loader:
            mfcc, mel, labels = mfcc.to(device), mel.to(device), labels.to(device)
            
            # Measure inference time
            start_time = time.time()
            
            # Call model based on type
            if model_type == 'cnn':
                outputs = model(mel)
            elif model_type == 'lstm':
                outputs = model(mfcc)
            elif model_type == 'fusion':
                if use_regression:
                    outputs, _ = model(mfcc, mel)
                else:
                    outputs = model(mfcc, mel)
            
            inference_time = (time.time() - start_time) * 1000  # ms
            inference_times.append(inference_time)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    avg_inference_time = np.mean(inference_times)
    
    return accuracy, avg_inference_time

def load_and_test_model(model_path: Path, model_class, test_loader, model_type: str, use_regression: bool = False):
    """Load a model and test it."""
    model_name = model_path.stem
    
    try:
        # Initialize model
        if use_regression:
            model = model_class(num_classes=2, use_regression=True)
        else:
            model = model_class(num_classes=2)
        
        # Load weights
        model.load_state_dict(torch.load(str(model_path), map_location=device))
        model.to(device)
        
        # Evaluate
        accuracy, inference_time = evaluate_model(model, test_loader, model_name, model_type, use_regression)
        
        return {
            'name': model_name,
            'accuracy': accuracy,
            'inference_time_ms': inference_time,
            'size_mb': model_path.stat().st_size / (1024 * 1024),
            'success': True
        }
    except Exception as e:
        print(f"❌ Failed to load {model_name}: {e}")
        return {
            'name': model_name,
            'success': False,
            'error': str(e)
        }

# ============================================================================
# Main Comparison
# ============================================================================

def compare_all_models():
    """Compare all models in models/model2/."""
    print("="*80)
    print("WAKE WORD MODEL COMPARISON")
    print("="*80)
    print()
    
    # Load test data
    print("Loading test data...")
    test_loader = load_test_data(batch_size=32)
    if test_loader is None:
        return
    print()
    
    # Define models to test
    models_dir = Path('models/model2')
    if not models_dir.exists():
        print(f"ERROR: {models_dir} not found!")
        return
    
    results = []
    
    # 1. CNN Model
    print("Testing CNN Model...")
    cnn_path = models_dir / 'cnn_model.pth'
    if cnn_path.exists():
        result = load_and_test_model(cnn_path, CNNClassifier, test_loader, 'cnn')
        results.append(result)
    print()
    
    # 2. LSTM Model
    print("Testing LSTM Model...")
    lstm_path = models_dir / 'lstm_model.pth'
    if lstm_path.exists():
        result = load_and_test_model(lstm_path, LSTMClassifier, test_loader, 'lstm')
        results.append(result)
    print()
    
    # 3. Fusion Model
    print("Testing Fusion Model...")
    fusion_path = models_dir / 'fusion_model.pth'
    if fusion_path.exists():
        result = load_and_test_model(fusion_path, FusionModel, test_loader, 'fusion')
        results.append(result)
    print()
    
    # 4. Gated Fusion Model
    print("Testing Gated Fusion Model...")
    gated_path = models_dir / 'gated_fusion_model.pth'
    if gated_path.exists():
        result = load_and_test_model(gated_path, GatedFusionLSTMCNN, test_loader, 'fusion')
        results.append(result)
    print()
    
    # 5. Best Model (Gated Fusion)
    print("Testing Best Model (Gated Fusion)...")
    best_path = models_dir / 'best_model.pth'
    if best_path.exists():
        result = load_and_test_model(best_path, GatedFusionLSTMCNN, test_loader, 'fusion')
        results.append(result)
    print()
    
    # 6. Gated Fusion + Regression
    print("Testing Gated Fusion + Regression...")
    gated_reg_path = models_dir / 'gated_fusion_regression_model.pth'
    if gated_reg_path.exists():
        result = load_and_test_model(gated_reg_path, GatedFusionLSTMCNN, test_loader, 'fusion', use_regression=True)
        results.append(result)
    print()
    
    # 7. Best Regression Model
    print("Testing Best Regression Model...")
    best_reg_path = models_dir / 'best_regression_model.pth'
    if best_reg_path.exists():
        result = load_and_test_model(best_reg_path, GatedFusionLSTMCNN, test_loader, 'fusion', use_regression=True)
        results.append(result)
    print()
    
    # Display results
    print("="*80)
    print("COMPARISON RESULTS")
    print("="*80)
    print()
    print(f"{'Model':<40} {'Accuracy':<12} {'Speed (ms)':<12} {'Size (MB)':<10}")
    print("-"*80)
    
    for result in results:
        if result['success']:
            print(f"{result['name']:<40} {result['accuracy']:>10.2f}% {result['inference_time_ms']:>10.1f}ms {result['size_mb']:>9.2f}MB")
    
    print()
    
    # Find best model
    successful_results = [r for r in results if r['success']]
    if successful_results:
        best_accuracy = max(successful_results, key=lambda x: x['accuracy'])
        fastest = min(successful_results, key=lambda x: x['inference_time_ms'])
        
        print("🏆 BEST ACCURACY:", best_accuracy['name'], f"({best_accuracy['accuracy']:.2f}%)")
        print("⚡ FASTEST:", fastest['name'], f"({fastest['inference_time_ms']:.1f}ms)")
    
    # Save results
    results_file = Path('model_comparison_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n📊 Results saved to: {results_file}")

if __name__ == '__main__':
    compare_all_models()
