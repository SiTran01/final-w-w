import os

# ==========================================
# CẤU HÌNH (SỬA ĐƯỜNG DẪN CỦA MÀY VÀO ĐÂY)
# ==========================================
FOLDER_PATH = r"D:\CODEs\DATN\new-traning\datasets\datasets\my_new\other" 

def rename_files():
    # Kiểm tra folder có tồn tại không
    if not os.path.exists(FOLDER_PATH):
        print(f"❌ Lỗi: Folder không tồn tại: {FOLDER_PATH}")
        return

    files = os.listdir(FOLDER_PATH)
    count = 0

    print(f"📂 Đang quét folder: {FOLDER_PATH} ...")

    for filename in files:
        old_path = os.path.join(FOLDER_PATH, filename)

        # Chỉ xử lý file, bỏ qua folder con
        if os.path.isfile(old_path):
            # Tách tên và đuôi (VD: 'my_wake_000' và '.wav')
            name_part, extension = os.path.splitext(filename)
            
            # Tạo tên mới: Thêm 'n' vào cuối tên
            new_filename = f"{name_part}n{extension}"
            new_path = os.path.join(FOLDER_PATH, new_filename)

            # Đổi tên
            os.rename(old_path, new_path)
            # print(f"✅ {filename} -> {new_filename}") # Bỏ comment nếu muốn in chi tiết
            count += 1

    print("-" * 30)
    print(f"🎉 XONG! Đã đổi tên {count} file.")
    print(f"VD: my_wake_000.wav -> my_wake_000n.wav")

if __name__ == "__main__":
    # Hỏi xác nhận cho chắc ăn
    print(f"⚠️  Sắp đổi tên toàn bộ file trong: {FOLDER_PATH}")
    choice = input("Mày có chắc chắn muốn chạy không? (y/n): ")
    if choice.lower() == 'y':
        rename_files()
    else:
        print("Đã hủy.")