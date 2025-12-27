import torch
import torch.nn as nn
import time
import numpy as np
import os

# ==========================================
# 1. ĐỊNH NGHĨA MODEL (BẮT BUỘC PHẢI CÓ ĐOẠN NÀY)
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
        self.fc = nn.Linear(256, num_classes); self.dropout = nn.Dropout(0.3)
    def forward(self, mfcc, mel):
        c, l = self.cnn(mel), self.lstm(mfcc)
        fused = torch.cat([c * torch.sigmoid(self.gate_cnn(c)), l * torch.sigmoid(self.gate_lstm(l))], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# 2. HÀM TEST TỐC ĐỘ (INT8)
# ==========================================
def test_inference_speed():
    MODEL_INT8 = "amazon_int8.pt"  # Đảm bảo file này đã được tạo từ bước trước
    device = torch.device('cpu')

    if not os.path.exists(MODEL_INT8):
        print(f"❌ Không tìm thấy file '{MODEL_INT8}'. Mày đã chạy 'make_quantized.py' chưa?")
        return

    # --- Load Model INT8 ---
    print("⏳ Đang load model INT8...")
    
    # B1: Tạo khung model gốc
    model_structure = AmazonGatedModel(num_classes=4).to(device)
    
    # B2: Chuyển khung sang dạng quantized (để khớp với file save)
    model_quantized = torch.quantization.quantize_dynamic(
        model_structure, {nn.LSTM, nn.Linear}, dtype=torch.qint8
    )
    
    # B3: Load trọng số vào
    try:
        model_quantized.load_state_dict(torch.load(MODEL_INT8, map_location=device, weights_only=False))
        model_quantized.eval()
        print("✅ Load Model INT8 thành công!")
    except Exception as e:
        print(f"❌ Lỗi load model: {e}"); return

    # --- Tạo dữ liệu giả ---
    # Giả lập 1 giây âm thanh (MFCC + Mel)
    dummy_mfcc = torch.randn(1, 40, 100).to(device) 
    dummy_mel = torch.randn(1, 64, 100).to(device)

    # --- Warm-up ---
    print("🔥 Warming up (làm nóng máy)...")
    for _ in range(10):
        with torch.no_grad():
            _ = model_quantized(dummy_mfcc, dummy_mel)

    # --- Đo tốc độ thật ---
    print("🚀 Đang đo tốc độ (Chạy 100 lần)...")
    latencies = []
    with torch.no_grad():
        for _ in range(100):
            t0 = time.time()
            _ = model_quantized(dummy_mfcc, dummy_mel)
            t1 = time.time()
            latencies.append((t1 - t0) * 1000) # Đổi sang ms

    avg_lat = np.mean(latencies)
    print("="*40)
    print(f"⚡ Tốc độ xử lý trung bình: {avg_lat:.2f} ms")
    print("="*40)

if __name__ == "__main__":
    test_inference_speed()