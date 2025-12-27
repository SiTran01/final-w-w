import sounddevice as sd
import numpy as np
from scipy.io import wavfile
import argparse

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('--duration', type=float, default=2.0, help='recording duration in seconds')
parser.add_argument('--output', type=str, default='myaudio.wav', help='output filename')
args = parser.parse_args()

# Recording parameters
sample_rate = 16000
duration = args.duration

print(f"={'='*50}")
print(f"GHI ÂM TỪ MICROPHONE")
print(f"={'='*50}")
print(f"Thời gian ghi: {duration} giây")
print(f"Sample rate: {sample_rate}Hz")
print(f"File output: {args.output}")
print(f"={'='*50}\n")

print(f"🎤 Đang ghi âm {duration}s... HÃY NÓI NGAY!")
audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
sd.wait()
print("✓ Hoàn tất ghi âm!")

# Convert to int16 for WAV file
audio_int16 = np.int16(audio * 32767)

# Save to file
wavfile.write(args.output, sample_rate, audio_int16)
print(f"✓ Đã lưu file: {args.output}")
print(f"\nĐể test với model, chạy:")
print(f'python test_classifier.py --model_dir "./runs/wake_run_classifier_balanced" --audio "{args.output}" --manifest wake --step 650')
