import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.quantization
import torchaudio.transforms as T
from scipy.io import wavfile
import numpy as np
from torch.utils.data import DataLoader, Dataset
import random
import warnings

# Tắt warning đỏ lòm
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CẤU HÌNH
# ==========================================
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets" # Đảm bảo đường dẫn đúng
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')
INPUT_MODEL = "amazon_best_model.pth"
OUTPUT_MODEL = "amazon_full_int8.pth"

# ==========================================
# 2. ĐỊNH NGHĨA MODEL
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

    def forward(self, x):
        return self.conv(x).view(x.size(0), -1)

    def fuse_model(self):
        for m in self.modules():
            if type(m) == nn.Sequential:
                torch.quantization.fuse_modules(m, ['0', '1', '2'], inplace=True)
                torch.quantization.fuse_modules(m, ['4', '5', '6'], inplace=True)
                torch.quantization.fuse_modules(m, ['8', '9', '10'], inplace=True)

class LSTMBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 64, 2, batch_first=True, bidirectional=True)
        
    def forward(self, x):
        x = x.transpose(1, 2)
        # --- ĐÃ XÓA DÒNG flatten_parameters() GÂY LỖI ---
        _, (h, _) = self.lstm(x)
        return torch.cat([h[-2], h[-1]], dim=1)

class AmazonGatedModelQuant(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.cnn = CNNBackbone()
        self.lstm = LSTMBackbone()
        self.gate_cnn = nn.Linear(128, 128)
        self.gate_lstm = nn.Linear(128, 128)
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)
        
        # Cổng Quantization
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, mfcc, mel):
        # 1. Quantize Input cho CNN (Chuyển Float -> Int8)
        mel = self.quant(mel) 
        
        # CNN chạy ở chế độ Int8 (đã fuse)
        c = self.cnn(mel.unsqueeze(1)) 
        
        # 2. Xử lý LSTM (Hybrid)
        # Vì LSTM Static rất khó setup, ta đưa về Float tạm thời để chạy qua LSTM
        # Điều này giúp nén được CNN (chiếm phần lớn) mà không làm hỏng LSTM
        c_float = self.dequant(c) 
        
        mfcc_float = mfcc # MFCC giữ nguyên Float
        l_float = self.lstm(mfcc_float)
        
        # 3. Gated Fusion (Chạy Float)
        gate_c = torch.sigmoid(self.gate_cnn(c_float))
        gate_l = torch.sigmoid(self.gate_lstm(l_float))
        
        fused = torch.cat([c_float * gate_c, l_float * gate_l], dim=1)
        
        out = self.fc(self.dropout(fused))
        return out

    def fuse_model(self):
        self.cnn.fuse_model()

# ==========================================
# 3. DATASET & CALIBRATION
# ==========================================
class CalibrationDataset(Dataset):
    def __init__(self, file_list):
        self.files = file_list
        self.mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40})
        self.mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64)

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            sr, audio = wavfile.read(path)
            if audio.size == 0: raise Exception("Empty file")
            
            # Convert audio
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            
            audio = torch.from_numpy(audio).unsqueeze(0)
            
            # Padding/Cutting
            if audio.size(1) > 16000: 
                audio = audio[:, :16000]
            else: 
                audio = F.pad(audio, (0, 16000 - audio.size(1)))
            
            mfcc = self.mfcc_t(audio).squeeze(0)
            mel = self.mel_t(audio).squeeze(0)
            
            # Norm
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
            mel = (mel - mel.mean()) / (mel.std() + 1e-6)
            return mfcc, mel
        except:
            # Trả về dummy tensor nếu lỗi file
            return torch.zeros(40, 101), torch.zeros(64, 101)

def get_calib_files():
    files = []
    if not os.path.exists(WAKE_DIR) or not os.path.exists(OTHER_DIR):
        print("❌ Lỗi: Không tìm thấy thư mục dataset!")
        return []
    for d in [WAKE_DIR, OTHER_DIR]:
        fs = [os.path.join(d, f) for f in os.listdir(d) if f.endswith('.wav')]
        files.extend(fs)
    if len(files) == 0:
        print("❌ Không tìm thấy file wav nào!")
        return []
    random.shuffle(files)
    return files[:200]

# ==========================================
# 4. MAIN
# ==========================================
def main():
    device = torch.device('cpu') # Bắt buộc CPU
    
    if not os.path.exists(INPUT_MODEL):
        print(f"❌ Không tìm thấy file {INPUT_MODEL}")
        return

    print("⏳ Đang load model gốc...")
    model = AmazonGatedModelQuant(num_classes=4).to(device)
    state_dict = torch.load(INPUT_MODEL, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    print("🔗 Đang Fuse các lớp CNN...")
    model.fuse_model()
    
    # Cấu hình Quantization
    backend = 'fbgemm' 
    model.qconfig = torch.quantization.get_default_qconfig(backend)
    torch.backends.quantized.engine = backend
    
    print("📏 Chuẩn bị Calibration...")
    torch.quantization.prepare(model, inplace=True)
    
    print("🧪 Đang chạy Calibration (Cho model học khoảng giá trị)...")
    calib_files = get_calib_files()
    if not calib_files: return

    dataset = CalibrationDataset(calib_files)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    with torch.no_grad():
        for i, (mfcc, mel) in enumerate(dataloader):
            if i % 2 == 0: print(f"   - Batch {i+1}...")
            model(mfcc, mel)
            
    print("📦 Đang chuyển đổi sang INT8 (Convert)...")
    torch.quantization.convert(model, inplace=True)
    
    torch.save(model.state_dict(), OUTPUT_MODEL)
    
    size_old = os.path.getsize(INPUT_MODEL) / 1024
    size_new = os.path.getsize(OUTPUT_MODEL) / 1024
    print("-" * 40)
    print(f"📉 Model gốc:       {size_old:.2f} KB")
    print(f"📉 Model Full INT8: {size_new:.2f} KB")
    print(f"🚀 Tỷ lệ giảm:      {size_old/size_new:.1f} lần")
    print("-" * 40)
    print("✅ Đã xong! File kết quả: " + OUTPUT_MODEL)

if __name__ == "__main__":
    main()