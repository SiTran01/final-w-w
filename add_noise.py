import wave
import numpy as np
import os
import sys

# ==========================================
# CẤU HÌNH NHIỄU
# ==========================================
INPUT_FILE = "stream.wav"       # File gốc (Sạch)
OUTPUT_FILE = "stream_noisy.wav" # File sau khi thêm nhiễu

# Độ mạnh của nhiễu (Từ 0.0 đến 1.0)
# 0.01 = Nhiễu rất nhẹ (Phòng kín)
# 0.05 = Nhiễu vừa (Tiếng quạt, điều hòa) -> KHUYÊN DÙNG TEST
# 0.10 = Nhiễu ồn (Quán cafe)
# 0.30 = Nhiễu rất mạnh (Đi ngoài đường) -> Model dễ toang
NOISE_FACTOR = 0.07

def add_noise_to_file():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Không tìm thấy file gốc: {INPUT_FILE}"); return

    # 1. Đọc file gốc
    try:
        wf = wave.open(INPUT_FILE, 'rb')
        params = wf.getparams()
        n_channels, sampwidth, framerate, n_frames, comptype, compname = params
        raw_data = wf.readframes(n_frames)
        wf.close()
    except:
        print("❌ File lỗi hoặc không phải WAV chuẩn. Hãy convert sang WAV trước.")
        return

    # Chuyển sang mảng số học
    signal = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)

    # 2. Tạo nhiễu (White Noise)
    # Tạo mảng ngẫu nhiên theo phân phối chuẩn (Gaussian Distribution)
    noise = np.random.normal(0, 1, len(signal))
    
    # Tính biên độ nhiễu dựa trên biên độ tín hiệu gốc
    # (Lấy max amplitude của signal để làm chuẩn)
    max_amp = np.max(np.abs(signal))
    augmented_signal = signal + noise * max_amp * NOISE_FACTOR

    # 3. Kẹp giá trị (Clipping) để không bị vỡ tiếng (Distortion)
    # Audio 16-bit chỉ chịu được từ -32768 đến 32767
    augmented_signal = np.clip(augmented_signal, -32768, 32767)

    # 4. Lưu file mới
    dest_wf = wave.open(OUTPUT_FILE, 'wb')
    dest_wf.setparams(params)
    dest_wf.writeframes(augmented_signal.astype(np.int16).tobytes())
    dest_wf.close()

    print("="*40)
    print(f"✅ Đã tạo file nhiễu: {OUTPUT_FILE}")
    print(f"🎚️  Mức độ nhiễu: {NOISE_FACTOR * 100}%")
    print("="*40)
    print("👉 Giờ hãy vào 'evaluate_file.py', sửa tên file thành 'stream_noisy.wav' để test!")

if __name__ == "__main__":
    add_noise_to_file()