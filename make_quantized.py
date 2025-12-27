import os
import torch
import torch.nn as nn

# ==========================================
# 1. ĐỊNH NGHĨA MODEL (Giữ nguyên)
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
# 2. XỬ LÝ LƯỢNG TỬ (INT8)
# ==========================================
def main():
    # Tên file gốc và file đích
    INPUT_MODEL = "amazon_best_model.pth"
    OUTPUT_MODEL = "amazon_int8.pt"  # Đuôi .pt hay .pth đều được

    if not os.path.exists(INPUT_MODEL):
        print("❌ Không tìm thấy file model gốc!"); return

    device = torch.device('cpu') # Quantize bắt buộc dùng CPU
    
    # 1. Load Model Gốc
    model_fp32 = AmazonGatedModel(num_classes=4).to(device)
    model_fp32.load_state_dict(torch.load(INPUT_MODEL, map_location=device))
    model_fp32.eval()

    print(f"📦 Model gốc (Float32): {os.path.getsize(INPUT_MODEL)/1024:.2f} KB")

    # 2. Thực hiện Dynamic Quantization
    # Nén các lớp Linear và LSTM về 8-bit (qint8)
    model_int8 = torch.quantization.quantize_dynamic(
        model_fp32, 
        {nn.LSTM, nn.Linear}, 
        dtype=torch.qint8
    )

    # 3. Lưu file mới
    torch.save(model_int8.state_dict(), OUTPUT_MODEL)
    
    # 4. So sánh kết quả
    size_old = os.path.getsize(INPUT_MODEL)
    size_new = os.path.getsize(OUTPUT_MODEL)
    ratio = size_old / size_new

    print("-" * 30)
    print(f"📉 Model nén (INT8):    {size_new/1024:.2f} KB")
    print(f"🚀 Giảm dung lượng:     {ratio:.1f} lần")
    print(f"✅ Đã tạo file: {OUTPUT_MODEL}")
    print("-" * 30)

if __name__ == "__main__":
    main()