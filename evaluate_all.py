import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from scipy.io import wavfile
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ==========================================
# 1. CẤU HÌNH CHUNG
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets" # Sửa đường dẫn nếu cần
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')

# NGƯỠNG ĐÁNH GIÁ CHUNG (Đã sửa thành 0.7 theo yêu cầu)
CONF_THRESHOLD = 0.6

# Danh sách các Model cần so sánh
MODELS_TO_EVALUATE = [
    {"name": "Best Model (4-Class)", "path": "amazon_best_model.pth",  "type": "fp32_4class"},
    {"name": "Quantized INT8",       "path": "amazon_int8.pt",         "type": "int8_4class"},
    {"name": "Binary (2-Class)",     "path": "amazon_2class_best.pth", "type": "fp32_2class"}
]

# ==========================================
# 2. ĐỊNH NGHĨA KIẾN TRÚC MODEL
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
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)
    def forward(self, mfcc, mel):
        c, l = self.cnn(mel), self.lstm(mfcc)
        fused = torch.cat([c * torch.sigmoid(self.gate_cnn(c)), l * torch.sigmoid(self.gate_lstm(l))], dim=1)
        return self.fc(self.dropout(fused))

# ==========================================
# 3. HÀM CHUẨN BỊ DỮ LIỆU
# ==========================================
def get_test_files(folder):
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.wav')]
    spk_map = {}
    for f in files:
        spk_id = os.path.basename(f).split('_')[0]
        if spk_id not in spk_map: spk_map[spk_id] = []
        spk_map[spk_id].append(f)
    spks = list(spk_map.keys())
    spks.sort()
    random.seed(SEED); random.shuffle(spks)
    te_ids = spks[int(len(spks)*0.85):]
    return [f for i in te_ids for f in spk_map[i]]

# Load danh sách file 1 lần dùng chung cho tất cả
print("⏳ Đang load danh sách file Test...")
WAKE_FILES = get_test_files(WAKE_DIR)
OTHER_FILES = get_test_files(OTHER_DIR)
print(f"✅ Test Set: {len(WAKE_FILES)} Wake | {len(OTHER_FILES)} Noise")

# ==========================================
# 4. ENGINE ĐÁNH GIÁ ĐA NĂNG
# ==========================================
def evaluate_single_model(config):
    name = config['name']
    path = config['path']
    m_type = config['type']
    
    print(f"\n🚀 Đang đánh giá model: {name}...")
    
    if not os.path.exists(path):
        print(f"❌ Không tìm thấy file: {path}")
        return None

    # --- 1. Load Model ---
    device = torch.device('cpu') # Mặc định CPU để công bằng với INT8
    if m_type == 'int8_4class':
        # Load Quantized
        model_fp32 = AmazonGatedModel(num_classes=4)
        model = torch.quantization.quantize_dynamic(
            model_fp32, {nn.LSTM, nn.Linear}, dtype=torch.qint8
        )
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False))
    elif m_type == 'fp32_2class':
        # Load 2-Class FP32
        model = AmazonGatedModel(num_classes=2)
        model.load_state_dict(torch.load(path, map_location=device))
    else:
        # Load 4-Class FP32 (Standard)
        model = AmazonGatedModel(num_classes=4)
        model.load_state_dict(torch.load(path, map_location=device))
        if torch.cuda.is_available(): 
            device = torch.device('cuda') # Cho phép GPU với model thường
            model = model.to(device)

    model.eval()

    # --- 2. Transforms ---
    mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(device)
    mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(device)

    # --- 3. Inference Loop ---
    y_true = []
    y_scores = []
    
    all_files = [(f, 0) for f in OTHER_FILES] + [(f, 1) for f in WAKE_FILES]
    
    for f_path, label in tqdm(all_files, desc=f"Testing {name}"):
        try:
            sr, audio = wavfile.read(f_path)
            audio = torch.from_numpy(audio.astype(np.float32) / 32768.0).unsqueeze(0)
            
            # Padding/Cutting
            if audio.size(1) > 16000:
                start = (audio.size(1) - 16000) // 2
                audio = audio[:, start:start+16000]
            else:
                audio = F.pad(audio, (0, 16000 - audio.size(1)))
            
            mfcc = mfcc_t(audio.to(device))
            mel = mel_t(audio.to(device))
            
            # Normalize
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
            mel = (mel - mel.mean()) / (mel.std() + 1e-6)
            
            with torch.no_grad():
                logits = model(mfcc, mel)
                probs = torch.softmax(logits, dim=1)
                
                # Logic lấy điểm số
                if m_type == 'fp32_2class':
                    score = probs[0, 1].item() # Chỉ lấy class 1
                else:
                    # Cộng 3 class (Center+Start+End) cho model 4 class
                    score = probs[0, 1].item() + probs[0, 2].item() + probs[0, 3].item()
            
            y_true.append(label)
            y_scores.append(score)
            
        except Exception as e:
            continue

    return y_true, y_scores

# ==========================================
# 5. CHẠY VÀ VẼ BIỂU ĐỒ SO SÁNH
# ==========================================
def run_comparison():
    results = {}
    
    # Chạy đánh giá từng model
    for config in MODELS_TO_EVALUATE:
        res = evaluate_single_model(config)
        if res:
            results[config['name']] = res

    print("\n🎨 Đang vẽ biểu đồ so sánh...")
    
    # Cấu hình Layout: 
    # Hàng 1: ROC Curve (To) | Score Distribution
    # Hàng 2: 3 Confusion Matrices nhỏ
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3)

    # --- PLOT 1: COMPARATIVE ROC CURVE ---
    ax_roc = fig.add_subplot(gs[0, 0:2]) # Chiếm 2/3 bề ngang hàng 1
    colors = ['blue', 'green', 'red']
    
    for idx, (name, (y_true, y_scores)) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=colors[idx], lw=2, label=f'{name} (AUC = {roc_auc:.4f})')
    
    ax_roc.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel('False Positive Rate (Tỷ lệ báo láo)', fontsize=12)
    ax_roc.set_ylabel('True Positive Rate (Tỷ lệ bắt đúng)', fontsize=12)
    ax_roc.set_title('So sánh ROC Curve giữa các Model', fontsize=14, fontweight='bold')
    ax_roc.legend(loc="lower right", fontsize=11)
    ax_roc.grid(alpha=0.3)

    # --- PLOT 2: SCORE DISTRIBUTION (Của Model tốt nhất - thường là cái đầu tiên) ---
    ax_dist = fig.add_subplot(gs[0, 2])
    best_name = MODELS_TO_EVALUATE[0]['name']
    if best_name in results:
        y_true, y_scores = results[best_name]
        pos_scores = [s for s, t in zip(y_scores, y_true) if t == 1]
        neg_scores = [s for s, t in zip(y_scores, y_true) if t == 0]
        
        ax_dist.hist(pos_scores, bins=50, alpha=0.6, color='green', label='Wake Word', density=True)
        ax_dist.hist(neg_scores, bins=50, alpha=0.6, color='red', label='Noise', density=True)
        ax_dist.set_title(f'Phân bố điểm\n({best_name})', fontsize=12)
        ax_dist.legend()
        ax_dist.set_xlabel('Confidence Score')

    # --- PLOT 3, 4, 5: CONFUSION MATRICES ---
    for idx, (name, (y_true, y_scores)) in enumerate(results.items()):
        if idx >= 3: break # Chỉ vẽ tối đa 3 cái
        ax_cm = fig.add_subplot(gs[1, idx])
        
        # --- ĐÃ SỬA: Dùng Threshold 0.7 ---
        y_pred = [1 if s >= CONF_THRESHOLD else 0 for s in y_scores]
        cm = confusion_matrix(y_true, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax_cm,
                   xticklabels=['Noise', 'Wake'], yticklabels=['Noise', 'Wake'])
        
        # Cập nhật tiêu đề để hiển thị đúng Threshold
        ax_cm.set_title(f'CM: {name}\n(Thresh={CONF_THRESHOLD})', fontsize=11)
        ax_cm.set_ylabel('Thực tế')
        ax_cm.set_xlabel('Dự đoán')

    plt.tight_layout()
    plt.savefig('model_comparison_report.png', dpi=300)
    print("✅ Đã xong! Mở file 'model_comparison_report.png' lên xem nhé.")
    plt.show()

if __name__ == "__main__":
    run_comparison()