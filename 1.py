import os
import random
import numpy as np
from scipy.io import wavfile
from tqdm import tqdm

# ==========================================
# 1. CẤU HÌNH
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED)

DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets" # Sửa lại đường dẫn nếu cần
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')

OUTPUT_WAV = "streaming_test_audio.wav"
OUTPUT_TXT = "streaming_ground_truth.txt"

SAMPLE_RATE = 16000
SILENCE_DURATION = 1.0 # 1 giây nghỉ giữa các từ
NUM_WAKE = 200
NUM_OTHER = 400

# ==========================================
# 2. HÀM LẤY FILE TEST (Giữ nguyên logic cũ để không lặp tập train)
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
    
    # Lấy 15% cuối làm tập test
    te_ids = spks[int(len(spks)*0.85):]
    return [f for i in te_ids for f in spk_map[i]]

# ==========================================
# 3. CHẠY GHÉP FILE
# ==========================================
def create_combined_audio():
    print("⏳ Đang lấy danh sách file...")
    all_wake = get_test_files(WAKE_DIR)
    all_other = get_test_files(OTHER_DIR)
    
    # Chỉ lấy đủ số lượng yêu cầu (nếu thiếu thì lấy hết)
    wake_subset = random.sample(all_wake, min(NUM_WAKE, len(all_wake)))
    other_subset = random.sample(all_other, min(NUM_OTHER, len(all_other)))
    
    print(f"✅ Đã chọn: {len(wake_subset)} Wake + {len(other_subset)} Other")
    
    # Gán nhãn để trộn: (Đường dẫn, Nhãn 1=Wake/0=Other)
    data_list = [(f, 1) for f in wake_subset] + [(f, 0) for f in other_subset]
    
    # Trộn ngẫu nhiên vị trí để xen kẽ
    random.shuffle(data_list)
    
    combined_audio = []
    ground_truth = [] # Lưu log: [Thời gian bắt đầu, Thời gian kết thúc, Nhãn]
    
    # Tạo đoạn im lặng 1s
    silence_samples = int(SAMPLE_RATE * SILENCE_DURATION)
    silence_chunk = np.zeros(silence_samples, dtype=np.float32)
    
    current_sample_pointer = 0
    
    print("🚀 Đang ghép file... (Chờ xíu)")
    for path, label in tqdm(data_list):
        # 1. Thêm im lặng trước mỗi file
        combined_audio.append(silence_chunk)
        current_sample_pointer += silence_samples
        
        # 2. Đọc và xử lý file âm thanh
        try:
            sr, audio = wavfile.read(path)
            
            # Convert sang float32 (-1.0 đến 1.0)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            
            # Đảm bảo đúng sample rate (nếu lệch thì bỏ qua hoặc phải resample, ở đây giả sử đúng hết 16k)
            if sr != SAMPLE_RATE:
                continue
                
            combined_audio.append(audio)
            
            # 3. Ghi log Ground Truth (Nếu là Wake Word)
            # Lưu lại thời điểm giây bắt đầu và kết thúc của từ đó trong file dài
            start_time = current_sample_pointer / SAMPLE_RATE
            duration = len(audio) / SAMPLE_RATE
            end_time = start_time + duration
            
            if label == 1:
                ground_truth.append(f"{start_time:.2f}s - {end_time:.2f}s | WAKE WORD | {os.path.basename(path)}")
            else:
                ground_truth.append(f"{start_time:.2f}s - {end_time:.2f}s | NOISE     | {os.path.basename(path)}")
            
            current_sample_pointer += len(audio)
            
        except Exception as e:
            print(f"Lỗi file {path}: {e}")
            continue

    # Thêm 1 giây im lặng kết thúc cho đẹp
    combined_audio.append(silence_chunk)

    # Nối tất cả lại thành 1 mảng numpy khổng lồ
    final_wave = np.concatenate(combined_audio)
    
    # Convert ngược lại int16 để lưu file wav chuẩn
    final_wave_int16 = (final_wave * 32767).astype(np.int16)
    
    # Lưu file WAV
    wavfile.write(OUTPUT_WAV, SAMPLE_RATE, final_wave_int16)
    
    # Lưu file Log Text
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(ground_truth))

    print("\n" + "="*50)
    print(f"🎉 XONG! File dài tổng cộng: {len(final_wave)/SAMPLE_RATE/60:.2f} phút")
    print(f"💾 Audio lưu tại: {OUTPUT_WAV}")
    print(f"📝 Ground Truth lưu tại: {OUTPUT_TXT}")
    print("👉 Ông mở file wav lên nghe thử, rồi mở file txt đối chiếu xem đúng không nhé!")

if __name__ == "__main__":
    create_combined_audio()