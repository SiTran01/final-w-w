import os
import json
import numpy as np
from scipy.io import wavfile
from tqdm import tqdm

# --- CẤU HÌNH ---
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OUTPUT_FILE = os.path.join(DATA_ROOT, 'wake_alignments.json')

def find_voice_activity(audio, sr):
    """
    Thuật toán đơn giản để tìm xem tiếng nói nằm ở đâu dựa vào độ to.
    """
    # 1. Chuyển về Mono và Float
    if len(audio.shape) > 1: audio = audio.mean(axis=1)
    audio = audio.astype(np.float32) / (np.max(np.abs(audio)) + 1e-9) # Normalize về -1..1

    # 2. Lấy trị tuyệt đối để tính năng lượng
    energy = np.abs(audio)

    # 3. Làm mượt (Moving Average) để bỏ qua nhiễu lặt vặt
    # Cửa sổ 50ms = 0.05 * sr (ví dụ 16000 * 0.05 = 800 mẫu)
    window_size = int(sr * 0.05)
    energy_smooth = np.convolve(energy, np.ones(window_size)/window_size, mode='same')

    # 4. Ngưỡng xác định tiếng nói (Threshold)
    # Lấy 15% của âm thanh to nhất làm ngưỡng
    threshold = 0.15 * np.max(energy_smooth)

    # 5. Tìm điểm bắt đầu và kết thúc vượt ngưỡng
    mask = energy_smooth > threshold
    indices = np.where(mask)[0]

    if len(indices) == 0:
        # Nếu file câm hoặc quá bé, lấy mặc định giữa file
        return 0.2, 0.8

    start_idx = indices[0]
    end_idx = indices[-1]

    # 6. Thêm lề (Padding) mỗi bên 100ms cho chắc ăn
    pad = int(sr * 0.1)
    start_idx = max(0, start_idx - pad)
    end_idx = min(len(audio), end_idx + pad)

    # 7. Tính tỉ lệ (0.0 -> 1.0)
    start_ratio = start_idx / len(audio)
    end_ratio = end_idx / len(audio)

    return start_ratio, end_ratio

def main():
    print(f"📂 Đang quét folder: {WAKE_DIR}")
    files = [f for f in os.listdir(WAKE_DIR) if f.endswith('.wav')]
    
    alignments = {}
    
    for f in tqdm(files, desc="Generating Alignments"):
        path = os.path.join(WAKE_DIR, f)
        try:
            sr, audio = wavfile.read(path)
            s, e = find_voice_activity(audio, sr)
            
            # Lưu vào dict
            alignments[f] = {
                "start_offset": round(s, 3), # Làm tròn 3 số lẻ
                "end_offset": round(e, 3)
            }
        except Exception as e:
            print(f"❌ Lỗi file {f}: {e}")
            # Lỗi thì dùng mặc định
            alignments[f] = {"start_offset": 0.2, "end_offset": 0.8}

    # Lưu ra file JSON
    with open(OUTPUT_FILE, 'w') as json_file:
        json.dump(alignments, json_file, indent=4)
    
    print(f"\n✅ Đã tạo xong: {OUTPUT_FILE}")
    print(f"📊 Tổng số file đã căn chỉnh: {len(alignments)}")

if __name__ == "__main__":
    main()