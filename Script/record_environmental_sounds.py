"""Record environmental sounds for better 'other' dataset.

Record various sounds that cause false positives:
- Fan noise
- Keyboard typing
- Mouse clicks
- Talking without wake word
- Music
- TV sounds
etc.
"""

import pyaudio
import wave
import os
import time

SAMPLE_RATE = 16000
CHUNK = 1024
DURATION = 1  # 1 second per sample

def record_sample(filename, duration=DURATION):
    """Record one audio sample."""
    p = pyaudio.PyAudio()
    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=CHUNK
    )
    
    print(f"Recording {filename}...")
    frames = []
    for _ in range(int(SAMPLE_RATE / CHUNK * duration)):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)
    
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    # Save as WAV
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b''.join(frames))
    
    print(f"✓ Saved {filename}")

def main():
    output_dir = "datasets/other_environmental"
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*80)
    print("ENVIRONMENTAL SOUNDS RECORDER")
    print("="*80)
    print("This will record 1-second samples of various sounds.")
    print("Each type will be recorded multiple times for diversity.\n")
    
    sound_types = [
        ("fan", "Turn on fan", 20),
        ("typing", "Type on keyboard", 30),
        ("talking", "Talk normally (NOT wake word)", 30),
        ("mouse", "Click mouse rapidly", 15),
        ("silence", "Complete silence", 10),
        ("music", "Play music in background", 20),
        ("tv", "TV/video sounds", 20),
    ]
    
    total_samples = 0
    
    for sound_type, instruction, count in sound_types:
        print(f"\n{'='*80}")
        print(f"Recording: {sound_type.upper()}")
        print(f"Instruction: {instruction}")
        print(f"Will record {count} samples (1 second each)")
        print(f"{'='*80}")
        
        input("Press ENTER to start recording...")
        
        for i in range(count):
            # Use speaker ID format for proper train/val/test split
            speaker_id = f"env_{sound_type}_{i // 10:03d}"
            filename = f"{speaker_id}_nohash_{i}.wav"
            filepath = os.path.join(output_dir, filename)
            
            record_sample(filepath, duration=DURATION)
            total_samples += 1
            
            # Small delay between recordings
            time.sleep(0.3)
        
        print(f"\n✓ Completed {count} samples of {sound_type}")
    
    print(f"\n{'='*80}")
    print(f"✅ RECORDING COMPLETE!")
    print(f"{'='*80}")
    print(f"Total samples recorded: {total_samples}")
    print(f"Saved to: {output_dir}")
    print(f"\nNext steps:")
    print(f"1. Copy files to datasets/other/:")
    print(f"   Copy-Item {output_dir}/*.wav datasets/other/")
    print(f"2. Retrain model:")
    print(f"   python train_custom_dataset.py")
    print(f"3. Test with new model!")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
