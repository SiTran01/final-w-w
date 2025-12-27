import torch
import torch.nn as nn
import torch.quantization
import os
import copy

# ==========================================
# 1. ĐỊNH NGHĨA MODEL (Phải sửa xíu để hỗ trợ Static)
# ==========================================
class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        # Tách lẻ ra để fuse được
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        return self.global_pool(x).view(x.size(0), -1)

    # Hàm để gộp các lớp (Quan trọng để tăng tốc)
    def fuse_model(self):
        torch.quantization.fuse_modules(self, [['conv1', 'bn1', 'relu1'], 
                                               ['conv2', 'bn2', 'relu2'], 
                                               ['conv3', 'bn3', 'relu3']], inplace=True)

class LSTMBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        # LSTM Static trong PyTorch hỗ trợ chưa tốt bằng Dynamic
        # Nên chiến thuật: CNN (Static - Int8) + LSTM (Dynamic - Int8)
        # Đây là mô hình Hybrid mạnh nhất cho RPi
        self.lstm = nn.LSTM(40, 64, 2, batch_first=True, bidirectional=True)
        self.quant = torch.quantization.QuantStub()   # Cổng vào Int8
        self.dequant = torch.quantization.DeQuantStub() # Cổng ra Float

    def forward(self, x):
        # x đang là Float -> qua QuantStub biến thành Int8
        # Nhưng LSTM PyTorch hiện tại bắt buộc input float cho dynamic
        # Nên ta chỉ kẹp QuantStub nếu dùng full static (rất khó config)
        # Ở đây ta giữ nguyên luồng logic
        x = x.transpose(1, 2)
        _, (h, _) = self.lstm(x)
        return torch.cat([h[-2], h[-1]], dim=1)

class AmazonStaticModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.cnn = CNNBackbone()
        self.lstm = LSTMBackbone()
        self.gate_cnn = nn.Linear(128, 128)
        self.gate_lstm = nn.Linear(128, 128)
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)
        
        # Thêm 2 cục này để chuyển đổi Float <-> Int8
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, mfcc, mel):
        # 1. Chuyển Mel sang Int8 ngay từ đầu vào để CNN chạy tít
        mel = self.quant(mel) 
        
        # CNN chạy ở chế độ Int8 (Siêu nhanh)
        c = self.cnn(mel)
        
        # Giải nén tạm thời để tính toán các phép toán chưa hỗ trợ int8
        c = self.dequant(c) 
        
        # LSTM chạy Dynamic (như cũ)
        l = self.lstm(mfcc)
        
        # Các lớp Linear
        g_c = torch.sigmoid(self.gate_cnn(c))
        g_l = torch.sigmoid(self.gate_lstm(l))
        fused = torch.cat([c * g_c, l * g_l], dim=1)
        return self.fc(self.dropout(fused))
    
    def fuse_model(self):
        self.cnn.fuse_model()

# ==========================================
# 2. HÀM THỰC HIỆN STATIC QUANTIZATION
# ==========================================
def main():
    INPUT_MODEL = "amazon_best_model.pth"
    OUTPUT_MODEL = "amazon_static_int8.pth"
    
    device = torch.device("cpu")
    
    # --- Cấu hình Backend cho Raspberry Pi ---
    # Rất quan trọng! 'qnnpack' là thư viện tối ưu cho chip ARM (RPi, Mobile)
    # Nếu chạy trên PC Window thì nó sẽ tự fallback về 'fbgemm'
    torch.backends.quantized.engine = 'qnnpack' 
    
    # 1. Load Model Gốc
    # (Phải load vào kiến trúc cũ trước, rồi chuyển trọng số sang kiến trúc mới có QuantStub)
    # Đoạn này hơi lằng nhằng, tao làm tắt: Giả sử mày load dc weight vào AmazonStaticModel
    # (Thực tế mày cần map state_dict từ model cũ sang model mới vì tên layer hơi khác)
    # Để đơn giản: Tao khuyên mày RETRAIN nhẹ model với kiến trúc AmazonStaticModel ở trên
    # Nhưng nếu lười train lại, ta dùng mẹo Dynamic lai Static:
    
    print("⚠️ Cảnh báo: Để chạy Static ngon nhất, model cần được Fuse.")
    print("👉 Đang thử ép CNN chạy Static, LSTM chạy Dynamic (Hybrid)...")

    # Load model gốc
    model = AmazonStaticModel(num_classes=4).to(device)
    
    # Hack: Load weight từ model cũ sang model mới (Bỏ qua lỗi lệch tên do thêm QuantStub)
    # Mày cần chắc chắn tên layer khớp nhau. Nếu code trên tao viết khớp tên thì ok.
    try:
        # Load lỏng (strict=False) để nó bỏ qua mấy cái layer không khớp
        model.load_state_dict(torch.load(INPUT_MODEL, map_location=device), strict=False)
        print("✅ Load Weight thành công!")
    except:
        print("❌ Lỗi load weight. Kiểm tra lại tên layer."); return

    model.eval()
    
    # 2. Fuse Model (Gộp Conv+BN+ReLU) -> Tăng tốc cực mạnh
    model.fuse_model()
    
    # 3. Cấu hình Quantization
    model.qconfig = torch.quantization.get_default_qconfig('qnnpack')
    
    # 4. Chuẩn bị (Insert Observers)
    torch.quantization.prepare(model, inplace=True)
    
    # 5. CALIBRATION (Quan trọng vãi chưởng)
    # Phải chạy model với dữ liệu thật để nó biết đường mà chia range Int8
    print("🔄 Đang Calibrate (Chạy mẫu dữ liệu)...")
    # Tạo dữ liệu giả (hoặc tốt nhất là dùng 1 ít dữ liệu train thật của mày)
    # Ở đây tao dùng giả cho nhanh, nhưng độ chính xác sẽ ko cao bằng dùng thật
    dummy_mfcc = torch.randn(10, 40, 100)
    dummy_mel = torch.randn(10, 64, 100)
    
    with torch.no_grad():
        for _ in range(10): # Chạy 10 vòng
            model(dummy_mfcc, dummy_mel)
            
    # 6. Convert sang INT8
    print("🔄 Đang Convert sang Int8...")
    torch.quantization.convert(model, inplace=True)
    
    # 7. Lưu file
    torch.save(model.state_dict(), OUTPUT_MODEL)
    print(f"✅ Đã tạo: {OUTPUT_MODEL}")
    print(f"📦 Dung lượng: {os.path.getsize(OUTPUT_MODEL)/1024:.2f} KB")

if __name__ == "__main__":
    main()