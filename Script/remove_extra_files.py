import os
import random

# Path to other folder
other_folder = r"d:\CODEs\DATN\new-traning\datasets\other"

# Get all wav files
all_files = [f for f in os.listdir(other_folder) if f.endswith('.wav')]

print(f"Total files in 'other' folder: {len(all_files)}")

# Number of files to remove
files_to_remove = 3500

if len(all_files) < files_to_remove:
    print(f"Error: Only {len(all_files)} files available, cannot remove {files_to_remove}")
else:
    # Randomly select files to remove
    files_to_delete = random.sample(all_files, files_to_remove)
    
    print(f"Removing {files_to_remove} random files...")
    
    removed_count = 0
    for filename in files_to_delete:
        filepath = os.path.join(other_folder, filename)
        try:
            os.remove(filepath)
            removed_count += 1
        except Exception as e:
            print(f"Error removing {filename}: {e}")
    
    print(f"Successfully removed {removed_count} files")
    
    # Check remaining files
    remaining_files = [f for f in os.listdir(other_folder) if f.endswith('.wav')]
    print(f"Remaining files in 'other' folder: {len(remaining_files)}")
