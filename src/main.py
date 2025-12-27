"""
Main Entry Point
Chỉ load và chạy CustomWakeWord. Mọi logic model nằm ở stream.py
"""
import sys
import os

# --- Cấu hình đường dẫn Import ---
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path: sys.path.append(current_dir)
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path: sys.path.append(root_dir)

try:
    # Import class từ file stream.py
    # Lưu ý: Python coi tên file là module. 
    # Nếu file stream của bạn tên là stream.py thì import stream
    # Nếu file stream của bạn tên là custom_wake_word.py thì import custom_wake_word
    from stream import CustomWakeWord 
except ImportError:
    try:
        from src.voice.custom_wake_word import CustomWakeWord
    except ImportError:
        print("❌ Lỗi: Không tìm thấy file stream.py hoặc class CustomWakeWord")
        sys.exit(1)

def main():
    print("\n--- SYSTEM STARTING ---")
    
    try:
        # Khởi tạo engine (Nó sẽ tự load 'amazon_best_model.pth' mặc định)
        engine = CustomWakeWord()
        
        # Chạy vòng lặp
        engine.run()
        
    except KeyboardInterrupt:
        print("\n👋 Bye bye!")
    except Exception as e:
        print(f"❌ Lỗi Fatal: {e}")

if __name__ == "__main__":
    main()