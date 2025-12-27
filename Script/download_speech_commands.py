"""
Download Google Speech Commands Dataset v2
Extract phonetically similar words to "seven"
"""

import os
import urllib.request
import tarfile
import shutil
from pathlib import Path

# Configuration
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
TEMP_DIR = os.path.join(DATA_ROOT, "temp_speech_commands")
TARGET_DIR = os.path.join(DATA_ROOT, "other")

# Google Speech Commands v2 URL
DATASET_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DATASET_FILE = os.path.join(DATA_ROOT, "speech_commands_v0.02.tar.gz")

# Words to extract (phonetically similar or contextually related to "seven")
TARGET_WORDS = [
    "seven",    # Already have, but good for validation
    "eleven",   # /ɪˈlɛvən/ - very similar!
    "six",      # Number context
    "eight",    # Number context
    "nine",     # Number context
    "ten",      # Number context
    "zero",     # Number context
    "one",      # Number context
    "two",      # Number context
    "three",    # Number context
    "four",     # Number context
    "five",     # Number context
]

def download_dataset():
    """Download Speech Commands dataset."""
    print("=" * 80)
    print("Phase 1.1: Downloading Google Speech Commands Dataset v2")
    print("=" * 80)
    
    os.makedirs(DATA_ROOT, exist_ok=True)
    
    if os.path.exists(DATASET_FILE):
        print(f"✓ Dataset already downloaded: {DATASET_FILE}")
        return
    
    print(f"Downloading from: {DATASET_URL}")
    print(f"Size: ~2.3 GB - This may take 10-20 minutes...")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"\rProgress: {percent}% ({count * block_size / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB)", end='')
    
    urllib.request.urlretrieve(DATASET_URL, DATASET_FILE, reporthook=progress_hook)
    print("\n✓ Download complete!")

def extract_dataset():
    """Extract tar.gz file."""
    print("\n" + "=" * 80)
    print("Phase 1.2: Extracting dataset")
    print("=" * 80)
    
    if os.path.exists(TEMP_DIR):
        print(f"✓ Already extracted: {TEMP_DIR}")
        return
    
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    print(f"Extracting to: {TEMP_DIR}")
    print("This may take 5-10 minutes...")
    
    with tarfile.open(DATASET_FILE, 'r:gz') as tar:
        tar.extractall(TEMP_DIR)
    
    print("✓ Extraction complete!")

def copy_target_words():
    """Copy target words to other folder."""
    print("\n" + "=" * 80)
    print("Phase 1.3: Copying target words")
    print("=" * 80)
    
    os.makedirs(TARGET_DIR, exist_ok=True)
    
    total_copied = 0
    
    for word in TARGET_WORDS:
        word_dir = os.path.join(TEMP_DIR, word)
        
        if not os.path.exists(word_dir):
            print(f"⚠️  Word not found: {word}")
            continue
        
        # Get all .wav files
        wav_files = [f for f in os.listdir(word_dir) if f.endswith('.wav')]
        
        print(f"\n📁 {word}: {len(wav_files)} samples")
        
        # Copy files
        copied = 0
        for wav_file in wav_files:
            src = os.path.join(word_dir, wav_file)
            
            # Rename to avoid conflicts: word_originalname.wav
            new_name = f"{word}_{wav_file}"
            dst = os.path.join(TARGET_DIR, new_name)
            
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1
        
        print(f"   ✓ Copied {copied} files")
        total_copied += copied
    
    print(f"\n" + "=" * 80)
    print(f"✅ Total copied: {total_copied} samples")
    print(f"✅ Destination: {TARGET_DIR}")
    print("=" * 80)

def cleanup():
    """Remove temporary files."""
    print("\n" + "=" * 80)
    print("Phase 1.4: Cleanup")
    print("=" * 80)
    
    # Ask user before deleting
    response = input(f"\nDelete temporary files? ({DATASET_FILE} and {TEMP_DIR}) [y/N]: ")
    
    if response.lower() == 'y':
        if os.path.exists(DATASET_FILE):
            os.remove(DATASET_FILE)
            print(f"✓ Deleted: {DATASET_FILE}")
        
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR)
            print(f"✓ Deleted: {TEMP_DIR}")
        
        print("✓ Cleanup complete! (Saved ~4 GB disk space)")
    else:
        print("⚠️  Keeping temporary files (you can delete manually later)")

def summarize():
    """Print summary."""
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    # Count files in other folder
    if os.path.exists(TARGET_DIR):
        other_files = [f for f in os.listdir(TARGET_DIR) if f.endswith('.wav')]
        print(f"\n📊 Other folder: {len(other_files)} samples")
        
        # Count by word
        word_counts = {}
        for f in other_files:
            word = f.split('_')[0]
            word_counts[word] = word_counts.get(word, 0) + 1
        
        print("\nBreakdown:")
        for word, count in sorted(word_counts.items()):
            print(f"   {word}: {count} samples")
    
    # Count wake samples
    wake_dir = os.path.join(DATA_ROOT, 'wake')
    if os.path.exists(wake_dir):
        wake_files = [f for f in os.listdir(wake_dir) if f.endswith('.wav')]
        print(f"\n📊 Wake folder: {len(wake_files)} samples")
    
    print("\n" + "=" * 80)
    print("✅ Phase 1.1 Complete: Speech Commands Downloaded!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Run: python generate_tts_confusables.py")
    print("2. Run: python download_podcasts.py")
    print("3. Run: python train_custom_dataset.py")

if __name__ == "__main__":
    try:
        download_dataset()
        extract_dataset()
        copy_target_words()
        cleanup()
        summarize()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
