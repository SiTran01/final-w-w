"""
Create balanced 'other' dataset by randomly sampling from Speech Commands.
Excludes 'seven' and samples ~4000 files from other words.
"""

import shutil
from pathlib import Path
import random

# Set seed for reproducibility
random.seed(42)

# Directories
source_dir = Path('datasets/temp_speech_commands')
target_dir = Path('datasets/other')

# Create target directory
target_dir.mkdir(parents=True, exist_ok=True)

# Get all directories except 'seven' and '_background_noise_'
exclude = {'seven', '_background_noise_'}
word_dirs = [d for d in source_dir.iterdir() if d.is_dir() and d.name not in exclude]

print(f"Found {len(word_dirs)} word directories")
print(f"Words: {', '.join([d.name for d in word_dirs])}")
print()

# Collect all audio files
all_files = []
for word_dir in word_dirs:
    audio_files = list(word_dir.glob('*.wav'))
    all_files.extend(audio_files)
    print(f"{word_dir.name}: {len(audio_files)} files")

print(f"\nTotal audio files: {len(all_files)}")

# Randomly sample 4000 files
target_count = 4000
if len(all_files) < target_count:
    print(f"WARNING: Only {len(all_files)} files available, using all")
    sampled_files = all_files
else:
    sampled_files = random.sample(all_files, target_count)

print(f"\nSampling {len(sampled_files)} files...")

# Copy files to target directory
for i, src_file in enumerate(sampled_files, 1):
    dst_file = target_dir / src_file.name
    shutil.copy2(src_file, dst_file)
    
    if i % 500 == 0:
        print(f"Copied {i}/{len(sampled_files)} files...")

print(f"\n✅ Done! Created {len(sampled_files)} 'other' samples in {target_dir}")
