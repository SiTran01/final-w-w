import os
import glob
import librosa
import soundfile as sf
import numpy as np

# Folder chứa 6 file dài của Google
INPUT_DIR = r"datasets\_background_noise_"
# Folder Other trong dataset của mày
OUTPUT_DIR = r"datasets\othermmmmmkk"

TARGET_SR = 16000
CHUNK_LEN = 16000 # 1 giây

def run():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    # Lấy các file .wav trong folder background
    files = glob.glob(os.path.join(INPUT_DIR, "*.wav"))
    print(f"🔪 Tìm thấy {len(files)} file dài. Đang băm nhỏ...")

    count = 0
    for file_path in files:
        filename = os.path.basename(file_path)
        try:
            # Load file dài
            y, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
            
            # Cắt từng khúc 1 giây
            # Bước nhảy (Stride) = 1 giây (không chồng lấn)
            for i in range(0, len(y) - CHUNK_LEN, CHUNK_LEN):
                chunk = y[i : i + CHUNK_LEN]
                
                # Lưu file con
                out_name = f"google_bg_{filename[:-4]}_{count:03d}.wav"
                out_path = os.path.join(OUTPUT_DIR, out_name)
                
                # Lưu chuẩn PCM_16 cho model dễ nuốt
                sf.write(out_path, chunk, TARGET_SR, subtype='PCM_16')
                count += 1
                
        except Exception as e:
            print(f"Lỗi: {e}")

    print(f"✅ XONG! Đã biến 6 file to thành {count} file nhỏ trong folder Other.")

if __name__ == "__main__":
    run()