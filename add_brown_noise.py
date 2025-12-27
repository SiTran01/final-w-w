import wave
import numpy as np
import os

# ==========================================
# CẤU HÌNH
# ==========================================
INPUT_FILE = "stream.wav"
OUTPUT_FILE = "stream_pink.wav"

# 0.1 (10%) là nghe tiếng mưa rào vừa phải
# 0.3 (30%) là nghe mưa to
NOISE_FACTOR = 0.05

def pink_noise(n):
    """
    Tạo Pink Noise bằng cách lọc White Noise qua biến đổi Fourier (1/f)
    """
    # 1. Tạo White Noise
    white = np.random.randn(n)
    
    # 2. Biến đổi sang miền tần số (FFT)
    X_white = np.fft.rfft(white)
    
    # 3. Tạo bộ lọc 1/f (Pink spectrum)
    freqs = np.fft.rfftfreq(n)
    # Tránh chia cho 0 ở tần số 0Hz
    scale = 1 / np.where(freqs == 0, 1, np.sqrt(freqs))
    
    # 4. Áp dụng bộ lọc
    X_pink = X_white * scale
    
    # 5. Biến đổi ngược lại miền thời gian (IFFT)
    pink = np.fft.irfft(X_pink)
    
    # 6. Chuẩn hóa về -1 đến 1
    pink = pink / np.max(np.abs(pink))
    return pink

def add_noise():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Không tìm thấy: {INPUT_FILE}"); return

    # Đọc file gốc
    wf = wave.open(INPUT_FILE, 'rb')
    params = wf.getparams()
    raw_data = wf.readframes(params.nframes)
    wf.close()

    signal = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)

    print("🌧️  Đang tạo Pink Noise (Tiếng mưa rơi)...")
    noise = pink_noise(len(signal))
    
    # Trộn nhiễu
    max_amp = np.max(np.abs(signal))
    augmented_signal = signal + (noise * max_amp * NOISE_FACTOR)

    # Kẹp biên độ (Clipping)
    augmented_signal = np.clip(augmented_signal, -32768, 32767)

    # Lưu file
    dest_wf = wave.open(OUTPUT_FILE, 'wb')
    dest_wf.setparams(params)
    dest_wf.writeframes(augmented_signal.astype(np.int16).tobytes())
    dest_wf.close()

    print("="*40)
    print(f"✅ Đã tạo: {OUTPUT_FILE}")
    print(f"🎚️  Mức nhiễu: {NOISE_FACTOR:.0%}")
    print("👉 File này chắc chắn nghe thấy tiếng rào rào!")
    print("="*40)

if __name__ == "__main__":
    add_noise()