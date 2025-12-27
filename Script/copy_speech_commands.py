"""
Copy diverse words from Google Speech Commands dataset
40 words x 100 files each = 4,000 other samples
"""
import os
import shutil
from pathlib import Path

# Source: Google Speech Commands dataset path
SOURCE_DIR = r"path/to/speech_commands"  # TODO: Điền path của bạn

# Destination
DEST_DIR = r"D:\CODEs\DATN\new-traning\datasets\other"

# Select 40 diverse words (EXCLUDE "seven" obviously)
SELECTED_WORDS = [
    'backward', 'bed', 'bird', 'cat', 'dog', 'down', 'eight', 'five',
    'follow', 'forward', 'four', 'go', 'happy', 'house', 'learn', 'left',
    'marvin', 'nine', 'no', 'off', 'on', 'one', 'right', 'sheila',
    'six', 'stop', 'three', 'tree', 'two', 'up', 'visual', 'wow',
    'yes', 'zero', 'bed', 'bird', 'cat', 'dog', 'eight', 'five'
]

FILES_PER_WORD = 100

def main():
    # Create dest dir
    os.makedirs(DEST_DIR, exist_ok=True)
    
    total_copied = 0
    
    for word in SELECTED_WORDS:
        word_dir = os.path.join(SOURCE_DIR, word)
        
        if not os.path.exists(word_dir):
            print(f"⚠️  Word '{word}' not found, skipping...")
            continue
        
        # Get all wav files
        files = [f for f in os.listdir(word_dir) if f.endswith('.wav')]
        
        # Take first FILES_PER_WORD files
        files_to_copy = files[:FILES_PER_WORD]
        
        # Copy files
        for filename in files_to_copy:
            src = os.path.join(word_dir, filename)
            dst = os.path.join(DEST_DIR, filename)
            shutil.copy2(src, dst)
            total_copied += 1
        
        print(f"✓ Copied {len(files_to_copy)} files from '{word}'")
    
    print(f"\n✅ Total copied: {total_copied} files")
    print(f"📁 Destination: {DEST_DIR}")

if __name__ == "__main__":
    main()
