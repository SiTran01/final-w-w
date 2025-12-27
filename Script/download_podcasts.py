"""
Download continuous speech from LibriVox (free audiobooks)
Chunk into 1-second segments for "other" class
"""

import os
import urllib.request
import zipfile
import numpy as np
import soundfile as sf
from pathlib import Path
import random

# Configuration
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
TEMP_DIR = os.path.join(DATA_ROOT, "temp_librivox")
OUTPUT_DIR = os.path.join(DATA_ROOT, "other")

# LibriSpeech (similar quality to podcasts, easier to download)
# Using dev-clean dataset (5.4 hours, 337 MB)
DATASET_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
DATASET_FILE = os.path.join(DATA_ROOT, "librispeech_dev_clean.tar.gz")

# Target number of 1-second chunks
TARGET_CHUNKS = 2000  # ~33 minutes of speech

def download_dataset():
    """Download LibriSpeech dataset."""
    print("=" * 80)
    print("Phase 1.3: Downloading Continuous Speech Dataset")
    print("=" * 80)
    
    os.makedirs(DATA_ROOT, exist_ok=True)
    
    if os.path.exists(DATASET_FILE):
        print(f"✓ Dataset already downloaded: {DATASET_FILE}")
        return
    
    print(f"Downloading from: {DATASET_URL}")
    print(f"Size: ~337 MB - This may take 5-10 minutes...")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"\rProgress: {percent}% ({count * block_size / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB)", end='')
    
    try:
        urllib.request.urlretrieve(DATASET_URL, DATASET_FILE, reporthook=progress_hook)
        print("\n✓ Download complete!")
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\nAlternative: Manual download")
        print(f"1. Visit: https://www.openslr.org/12")
        print(f"2. Download: dev-clean.tar.gz")
        print(f"3. Place at: {DATASET_FILE}")
        exit(1)

def extract_dataset():
    """Extract tar.gz file."""
    print("\n" + "=" * 80)
    print("Phase 1.3.2: Extracting dataset")
    print("=" * 80)
    
    if os.path.exists(TEMP_DIR):
        print(f"✓ Already extracted: {TEMP_DIR}")
        return
    
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    print(f"Extracting to: {TEMP_DIR}")
    print("This may take 5-10 minutes...")
    
    import tarfile
    
    try:
        with tarfile.open(DATASET_FILE, 'r:gz') as tar:
            tar.extractall(TEMP_DIR)
        print("✓ Extraction complete!")
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        exit(1)

def find_audio_files():
    """Find all audio files in extracted dataset."""
    audio_files = []
    
    for root, dirs, files in os.walk(TEMP_DIR):
        for file in files:
            if file.endswith('.flac') or file.endswith('.wav'):
                audio_files.append(os.path.join(root, file))
    
    return audio_files

def chunk_audio_file(audio_path, chunk_duration=1.0, max_chunks=None):
    """
    Chunk audio file into fixed-duration segments.
    
    Returns list of (audio_chunk, sample_rate) tuples.
    """
    try:
        # Load audio
        audio, sr = sf.read(audio_path)
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        
        # Resample to 16kHz if needed
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000
        
        # Calculate chunk size
        chunk_size = int(chunk_duration * sr)
        
        # Chunk audio
        chunks = []
        for i in range(0, len(audio) - chunk_size, chunk_size // 2):  # 50% overlap
            chunk = audio[i:i+chunk_size]
            
            if len(chunk) == chunk_size:
                chunks.append(chunk)
                
                if max_chunks and len(chunks) >= max_chunks:
                    break
        
        return chunks
    
    except Exception as e:
        print(f"⚠️  Error processing {audio_path}: {e}")
        return []

def contains_wake_word(audio_chunk, sr=16000):
    """
    Check if audio chunk contains "seven" (basic check).
    This is a placeholder - in production, you'd use ASR.
    """
    # For now, we assume LibriSpeech doesn't contain "seven" frequently
    # In production, run ASR transcription and filter
    return False

def process_continuous_speech():
    """Process continuous speech into 1-second chunks."""
    print("\n" + "=" * 80)
    print("Phase 1.3.3: Chunking Continuous Speech")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Find all audio files
    audio_files = find_audio_files()
    
    if not audio_files:
        print("❌ No audio files found!")
        return
    
    print(f"Found {len(audio_files)} audio files")
    print(f"Generating {TARGET_CHUNKS} 1-second chunks...")
    
    # Shuffle for randomness
    random.shuffle(audio_files)
    
    total_chunks = 0
    
    for audio_path in audio_files:
        if total_chunks >= TARGET_CHUNKS:
            break
        
        # Chunk this file
        chunks_needed = min(50, TARGET_CHUNKS - total_chunks)  # Max 50 chunks per file
        chunks = chunk_audio_file(audio_path, chunk_duration=1.0, max_chunks=chunks_needed)
        
        # Save chunks
        for i, chunk in enumerate(chunks):
            filename = f"continuous_speech_{total_chunks:05d}.wav"
            output_path = os.path.join(OUTPUT_DIR, filename)
            
            # Skip if exists
            if os.path.exists(output_path):
                total_chunks += 1
                continue
            
            try:
                sf.write(output_path, chunk, 16000)
                total_chunks += 1
                
                if total_chunks % 100 == 0:
                    print(f"   Generated {total_chunks}/{TARGET_CHUNKS} chunks...", end='\r')
            
            except Exception as e:
                print(f"   ⚠️  Error saving chunk: {e}")
        
        if total_chunks >= TARGET_CHUNKS:
            break
    
    print(f"\n✓ Generated {total_chunks} continuous speech chunks")
    print(f"✓ Destination: {OUTPUT_DIR}")

def cleanup():
    """Remove temporary files."""
    print("\n" + "=" * 80)
    print("Phase 1.3.4: Cleanup")
    print("=" * 80)
    
    # Ask user before deleting
    response = input(f"\nDelete temporary files? ({DATASET_FILE} and {TEMP_DIR}) [y/N]: ")
    
    if response.lower() == 'y':
        if os.path.exists(DATASET_FILE):
            os.remove(DATASET_FILE)
            print(f"✓ Deleted: {DATASET_FILE}")
        
        if os.path.exists(TEMP_DIR):
            import shutil
            shutil.rmtree(TEMP_DIR)
            print(f"✓ Deleted: {TEMP_DIR}")
        
        print("✓ Cleanup complete!")
    else:
        print("⚠️  Keeping temporary files")

def summarize():
    """Print summary."""
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    if os.path.exists(OUTPUT_DIR):
        other_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.wav')]
        print(f"\n📊 Other folder: {len(other_files)} samples")
        
        # Count by type
        counts = {
            'Speech Commands': 0,
            'TTS Confusables': 0,
            'Continuous Speech': 0,
        }
        
        for f in other_files:
            if f.startswith('tts_'):
                counts['TTS Confusables'] += 1
            elif f.startswith('continuous_speech_'):
                counts['Continuous Speech'] += 1
            else:
                counts['Speech Commands'] += 1
        
        print("\nBreakdown:")
        for category, count in counts.items():
            print(f"   {category}: {count} samples")
    
    # Count wake samples
    wake_dir = os.path.join(DATA_ROOT, 'wake')
    if os.path.exists(wake_dir):
        wake_files = [f for f in os.listdir(wake_dir) if f.endswith('.wav')]
        print(f"\n📊 Wake folder: {len(wake_files)} samples")
    
    print("\n" + "=" * 80)
    print("✅ Phase 1 Complete: Negative Data Collection Done!")
    print("=" * 80)
    print("\nDataset ready for discriminative training!")
    print("\nNext step:")
    print("   python train_discriminative.py")

if __name__ == "__main__":
    # Check dependencies
    missing_deps = []
    
    try:
        import librosa
    except ImportError:
        missing_deps.append("librosa")
    
    try:
        import soundfile
    except ImportError:
        missing_deps.append("soundfile")
    
    if missing_deps:
        print("❌ Missing dependencies:")
        for dep in missing_deps:
            print(f"   pip install {dep}")
        exit(1)
    
    try:
        download_dataset()
        extract_dataset()
        process_continuous_speech()
        cleanup()
        summarize()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
