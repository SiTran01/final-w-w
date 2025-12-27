import os
import glob
import numpy as np
import librosa
import soundfile as sf

# ==========================================
# CẤU HÌNH (SỬA LẠI ĐƯỜNG DẪN CỦA MÀY)
# ==========================================
SOURCE_FOLDER = r"abc-voice"          # Folder chứa file .m4a gốc của m
OUTPUT_BASE = r"datasets/uu_new"   # Nơi xuất file wav (Int16 chuẩn)

TARGET_SR = 16000       # 16kHz
TARGET_LEN = 16000      # 1 giây
TOP_DB = 30             # Độ nhạy cắt (30 là chuẩn, nếu cắt mất chữ thì tăng lên 35-40)
MIN_LEN_MS = 200        # Bỏ qua âm thanh rác < 200ms

# ==========================================
# HÀM XỬ LÝ
# ==========================================

def ensure_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_chunk(audio, filename, save_dir):
    """Lưu đoạn âm thanh đã cắt vào giữa khung 1 giây"""
    # 1. Cắt bớt nếu dài quá 1s
    if len(audio) > TARGET_LEN:
        center = len(audio) // 2
        start = center - (TARGET_LEN // 2)
        audio = audio[start : start + TARGET_LEN]
    
    # 2. Tạo khung 1 giây im lặng
    final_buffer = np.zeros(TARGET_LEN, dtype=np.float32)
    
    # 3. Đặt audio vào giữa
    start_pos = (TARGET_LEN - len(audio)) // 2
    final_buffer[start_pos : start_pos + len(audio)] = audio
    
    # 4. Xuất file (QUAN TRỌNG NHẤT: ÉP KIỂU PCM_16)
    out_path = os.path.join(save_dir, filename)
    
    # Dòng này sửa lỗi 0% Recall (Lưu Int16 thay vì Float32)
    sf.write(out_path, final_buffer, TARGET_SR, subtype='PCM_16')

def process_audio_files():
    # Xóa folder cũ hoặc tạo mới để tránh lẫn lộn
    ensure_folder(os.path.join(OUTPUT_BASE, "wake"))
    ensure_folder(os.path.join(OUTPUT_BASE, "other"))

    files = glob.glob(os.path.join(SOURCE_FOLDER, "*.m4a"))
    if not files:
        print(f"❌ Không tìm thấy file .m4a nào trong {SOURCE_FOLDER}")
        return

    print(f"🚀 Tìm thấy {len(files)} file. Đang xử lý chuẩn PCM 16-bit...")
    total_chunks = 0

    for file_path in files:
        filename = os.path.basename(file_path)
        name_no_ext = os.path.splitext(filename)[0].strip().lower()
        
        print(f"🎧 Xử lý: {filename} ...")
        
        try:
            # Load file (Librosa load mặc định ra Float32, kệ nó, tí mình save Int16 sau)
            y, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
            
            # Trim & Normalize
            y, _ = librosa.effects.trim(y, top_db=TOP_DB)
            y = librosa.util.normalize(y)

            # Cắt từ
            intervals = librosa.effects.split(y, top_db=TOP_DB, frame_length=2048, hop_length=512)

            # Phân loại
            is_wake_word = False
            if "seven" in name_no_ext:
                # Nếu tên file có "seven" nhưng lại dính mấy từ bẫy -> Là Other
                if any(x in name_no_ext for x in ["seventy", "seventh", "several", "up"]):
                    is_wake_word = False
                else:
                    is_wake_word = True
            
            save_folder = os.path.join(OUTPUT_BASE, "wake" if is_wake_word else "other")
            prefix = "my_wake" if is_wake_word else f"trap_{name_no_ext.replace(' ', '_')}"

            # Lưu từng từ
            count = 0
            for start, end in intervals:
                chunk = y[start:end]
                if len(chunk) < (TARGET_SR * MIN_LEN_MS / 1000): continue
                
                # Padding nhẹ 0.05s
                pad_len = int(0.05 * TARGET_SR)
                start_pad = max(0, start - pad_len)
                end_pad = min(len(y), end + pad_len)
                chunk_padded = y[start_pad:end_pad]

                out_name = f"{prefix}_{count:03d}.wav"
                save_chunk(chunk_padded, out_name, save_folder)
                count += 1
                total_chunks += 1

        except Exception as e:
            print(f"❌ Lỗi file {filename}: {e}")

    print("\n" + "="*50)
    print(f"✅ XONG! Đã tạo ra {total_chunks} file wav (Chuẩn PCM_16).")
    print(f"📁 Folder: {OUTPUT_BASE}")

if __name__ == "__main__":
    process_audio_files()