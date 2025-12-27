"""
Generate ground truth alignments for wake word dataset.
Uses energy-based Voice Activity Detection to find actual wake word boundaries.

This implements the alignment strategy from Amazon's paper:
"Precise wake word boundary detection for improved streaming recognition"
"""

import os
import json
import numpy as np
import torch
import torchaudio
from scipy.io import wavfile
from tqdm import tqdm

# Parameters
SAMPLE_RATE = 16000
ENERGY_THRESHOLD = 0.02  # Adjust based on your data
MIN_SILENCE_DURATION = 0.1  # 100ms minimum silence
MIN_SPEECH_DURATION = 0.2  # 200ms minimum speech (wake word typically 300-800ms)

def compute_energy(audio, frame_length=400, hop_length=160):
    """Compute frame-wise energy."""
    # Pad audio
    n_frames = 1 + (len(audio) - frame_length) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_length),
        strides=(audio.strides[0] * hop_length, audio.strides[0])
    )
    energy = np.sum(frames ** 2, axis=1)
    return energy

def find_speech_boundaries(audio, sample_rate=SAMPLE_RATE):
    """
    Find start and end of speech using energy-based VAD.
    Returns: (start_sample, end_sample)
    """
    # Normalize audio
    audio = audio.astype(np.float32)
    if audio.dtype == np.int16:
        audio = audio / 32768.0
    elif audio.dtype == np.int32:
        audio = audio / 2147483648.0
    
    # Compute energy
    frame_length = int(0.025 * sample_rate)  # 25ms frames
    hop_length = int(0.010 * sample_rate)    # 10ms hop
    
    energy = compute_energy(audio, frame_length, hop_length)
    
    # Normalize energy
    energy = (energy - energy.min()) / (energy.max() - energy.min() + 1e-10)
    
    # Threshold
    speech_frames = energy > ENERGY_THRESHOLD
    
    # Find first and last speech frame
    speech_indices = np.where(speech_frames)[0]
    
    if len(speech_indices) == 0:
        # No speech detected, return full audio
        return 0, len(audio)
    
    first_frame = speech_indices[0]
    last_frame = speech_indices[-1]
    
    # Convert frame indices to sample indices
    start_sample = max(0, first_frame * hop_length - frame_length // 2)
    end_sample = min(len(audio), (last_frame + 1) * hop_length + frame_length // 2)
    
    # Ensure minimum duration
    duration_samples = end_sample - start_sample
    min_duration_samples = int(MIN_SPEECH_DURATION * sample_rate)
    
    if duration_samples < min_duration_samples:
        # Expand to minimum duration
        center = (start_sample + end_sample) // 2
        start_sample = max(0, center - min_duration_samples // 2)
        end_sample = min(len(audio), center + min_duration_samples // 2)
    
    return start_sample, end_sample

def process_wake_dataset(wake_dir, output_json):
    """
    Process all wake word files and generate alignment annotations.
    
    Output format:
    {
        "filename.wav": {
            "start_sample": 1234,
            "end_sample": 9876,
            "start_offset": 0.15,  # start_sample / sample_rate
            "end_offset": 0.65,    # end_sample / sample_rate
            "duration": 0.5
        }
    }
    """
    alignments = {}
    
    wake_files = [f for f in os.listdir(wake_dir) if f.endswith('.wav')]
    
    print(f"Processing {len(wake_files)} wake word files...")
    
    for filename in tqdm(wake_files):
        filepath = os.path.join(wake_dir, filename)
        
        try:
            # Load audio
            sr, audio = wavfile.read(filepath)
            
            # Find boundaries
            start_sample, end_sample = find_speech_boundaries(audio, sr)
            
            # Calculate offsets (normalized to [0, 1] for 1-second window)
            audio_length = len(audio)
            start_offset = start_sample / audio_length
            end_offset = end_sample / audio_length
            duration = (end_sample - start_sample) / sr
            
            alignments[filename] = {
                "start_sample": int(start_sample),
                "end_sample": int(end_sample),
                "start_offset": float(start_offset),
                "end_offset": float(end_offset),
                "duration": float(duration),
                "sample_rate": int(sr),
                "total_samples": int(audio_length)
            }
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue
    
    # Save alignments
    with open(output_json, 'w') as f:
        json.dump(alignments, f, indent=2)
    
    print(f"\n✓ Saved alignments to {output_json}")
    print(f"✓ Processed {len(alignments)}/{len(wake_files)} files")
    
    # Statistics
    durations = [a['duration'] for a in alignments.values()]
    print(f"\nAlignment Statistics:")
    print(f"  Mean duration: {np.mean(durations):.3f}s")
    print(f"  Std duration: {np.std(durations):.3f}s")
    print(f"  Min duration: {np.min(durations):.3f}s")
    print(f"  Max duration: {np.max(durations):.3f}s")
    
    return alignments

def visualize_alignment(audio_path, alignment, save_path=None):
    """Visualize audio with detected boundaries."""
    import matplotlib.pyplot as plt
    
    sr, audio = wavfile.read(audio_path)
    audio = audio.astype(np.float32) / 32768.0
    
    time = np.arange(len(audio)) / sr
    
    plt.figure(figsize=(12, 4))
    plt.plot(time, audio, alpha=0.7, label='Audio')
    
    start_time = alignment['start_sample'] / sr
    end_time = alignment['end_sample'] / sr
    
    plt.axvline(start_time, color='g', linestyle='--', label=f'Start: {start_time:.3f}s')
    plt.axvline(end_time, color='r', linestyle='--', label=f'End: {end_time:.3f}s')
    plt.axvspan(start_time, end_time, alpha=0.2, color='yellow', label='Wake Word')
    
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(f'Wake Word Alignment: {os.path.basename(audio_path)}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()

if __name__ == "__main__":
    # Configuration
    DATA_ROOT = os.path.join(os.path.dirname(__file__), 'datasets')
    WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
    OUTPUT_JSON = os.path.join(DATA_ROOT, 'wake_alignments.json')
    
    print("="*80)
    print("Generating Ground Truth Alignments for Wake Word Dataset")
    print("="*80)
    
    # Process dataset
    alignments = process_wake_dataset(WAKE_DIR, OUTPUT_JSON)
    
    # Visualize a few examples
    print("\nGenerating sample visualizations...")
    viz_dir = os.path.join(DATA_ROOT, 'alignment_visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    
    sample_files = list(alignments.keys())[:5]  # First 5 files
    for filename in sample_files:
        audio_path = os.path.join(WAKE_DIR, filename)
        viz_path = os.path.join(viz_dir, filename.replace('.wav', '_alignment.png'))
        visualize_alignment(audio_path, alignments[filename], viz_path)
    
    print(f"\n✓ All done! Use this alignment data in training by loading {OUTPUT_JSON}")
