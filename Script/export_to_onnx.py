import torch
import torch.nn as nn
import torchaudio.transforms as T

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
# Export to ONNX
# ============================================================================

print("Loading PyTorch model...")
device = torch.device('cpu')  # ONNX export requires CPU
model = GatedFusionLSTMCNN(num_classes=2)
model.load_state_dict(torch.load('gated_fusion_model.pth', map_location=device))
model.eval()
print("Model loaded successfully!")

# Create dummy inputs (batch_size=1, features, time)
dummy_mfcc = torch.randn(1, 40, 100)  # (batch, n_mfcc, time)
dummy_mel = torch.randn(1, 64, 100)   # (batch, n_mels, time)

print("\nExporting to ONNX format...")
torch.onnx.export(
    model,
    (dummy_mfcc, dummy_mel),
    "wake_word_model.onnx",
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['mfcc', 'mel'],
    output_names=['output'],
    dynamic_axes={
        'mfcc': {0: 'batch_size', 2: 'time'},
        'mel': {0: 'batch_size', 2: 'time'},
        'output': {0: 'batch_size'}
    }
)

print("✓ ONNX model exported to: wake_word_model.onnx")

# ============================================================================
# Verify ONNX model
# ============================================================================

print("\nVerifying ONNX model...")
try:
    import onnx
    import onnxruntime as ort
    
    # Load ONNX model
    onnx_model = onnx.load("wake_word_model.onnx")
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model is valid!")
    
    # Test inference
    print("\nTesting ONNX inference...")
    ort_session = ort.InferenceSession("wake_word_model.onnx")
    
    # PyTorch inference
    with torch.no_grad():
        pytorch_output = model(dummy_mfcc, dummy_mel)
    
    # ONNX inference
    onnx_inputs = {
        'mfcc': dummy_mfcc.numpy(),
        'mel': dummy_mel.numpy()
    }
    onnx_output = ort_session.run(None, onnx_inputs)[0]
    
    # Compare results
    import numpy as np
    diff = np.abs(pytorch_output.numpy() - onnx_output).max()
    print(f"Max difference between PyTorch and ONNX: {diff:.6f}")
    
    if diff < 1e-4:
        print("✓ ONNX model produces same results as PyTorch!")
    else:
        print("⚠ Warning: ONNX output differs from PyTorch")
    
    # Model size
    import os
    size_mb = os.path.getsize("wake_word_model.onnx") / (1024 * 1024)
    print(f"\nModel size: {size_mb:.2f} MB")
    
except ImportError:
    print("⚠ onnx and onnxruntime not installed.")
    print("To verify, run: pip install onnx onnxruntime")

print("\n" + "="*80)
print("Export complete!")
print("="*80)
print("\nNext steps:")
print("1. Copy 'wake_word_model.onnx' to your embedded device")
print("2. Use ONNX Runtime for inference:")
print("   - C++: https://onnxruntime.ai/docs/get-started/with-cpp.html")
print("   - Python: pip install onnxruntime")
print("   - Mobile: ONNX Runtime Mobile")
print("   - Embedded: ONNX Runtime for ARM/edge devices")
