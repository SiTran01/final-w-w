"""Generate better 'other' samples for wake word training.

Problem: Current 'other' samples are single words (yes, no, up, down...) from Speech Commands
- Too similar to wake word "seven" (both are short, clear single words)
- Model can't distinguish streaming speech from wake word

Solution: Generate realistic 'other' samples that simulate real-world scenarios:
1. Concatenate multiple words → continuous speech
2. Mix with background noise
3. Generate silence with noise
4. Create partial/similar-sounding phrases
5. Extract random segments from longer audio
"""

import os
import random
import numpy as np
from scipy.io import wavfile
from pathlib import Path
import shutil

# Paths
SPEECH_COMMANDS_ROOT = "datasets"  # Your Speech Commands dataset
WAKE_DIR = os.path.join(SPEECH_COMMANDS_ROOT, "wake")
CURRENT_OTHER_DIR = os.path.join(SPEECH_COMMANDS_ROOT, "other")
NEW_OTHER_DIR = os.path.join(SPEECH_COMMANDS_ROOT, "other_improved")
BACKGROUND_NOISE_DIR = os.path.join(SPEECH_COMMANDS_ROOT, "_background_noise_")

SAMPLE_RATE = 16000
TARGET_LENGTH = 16000  # 1 second

def load_audio(filepath):
    """Load audio file and convert to float32."""
    sr, audio = wavfile.read(filepath)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    return audio

def save_audio(filepath, audio):
    """Save audio as int16 WAV."""
    audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    wavfile.write(filepath, SAMPLE_RATE, audio_int16)

def pad_or_trim(audio, target_length=TARGET_LENGTH):
    """Pad or trim audio to target length."""
    if len(audio) < target_length:
        pad = target_length - len(audio)
        audio = np.pad(audio, (0, pad), mode='constant')
    elif len(audio) > target_length:
        audio = audio[:target_length]
    return audio

def load_background_noise():
    """Load all background noise files."""
    noise_files = []
    if os.path.exists(BACKGROUND_NOISE_DIR):
        for f in os.listdir(BACKGROUND_NOISE_DIR):
            if f.endswith('.wav'):
                try:
                    audio = load_audio(os.path.join(BACKGROUND_NOISE_DIR, f))
                    noise_files.append(audio)
                except Exception as e:
                    print(f"Warning: Could not load {f}: {e}")
    print(f"Loaded {len(noise_files)} background noise files")
    return noise_files

def mix_noise(audio, noise_list, snr_db=10):
    """Mix background noise with audio."""
    if not noise_list or len(audio) == 0:
        return audio
    
    noise = random.choice(noise_list)
    
    # Random crop from noise
    if len(noise) < len(audio):
        repeats = (len(audio) // len(noise)) + 1
        noise = np.tile(noise, repeats)
    
    start = random.randint(0, len(noise) - len(audio))
    noise = noise[start:start+len(audio)]
    
    # Mix with SNR
    signal_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)
    
    snr_linear = 10 ** (snr_db / 10.0)
    scale = np.sqrt(signal_power / (snr_linear * noise_power + 1e-10))
    
    mixed = audio + scale * noise
    # Normalize to prevent clipping
    max_val = np.abs(mixed).max()
    if max_val > 1.0:
        mixed = mixed / max_val * 0.95
    
    return mixed

def concatenate_words(word_files, num_words=3):
    """Concatenate multiple single words to create continuous speech."""
    selected = random.sample(word_files, min(num_words, len(word_files)))
    
    audios = []
    for f in selected:
        try:
            audio = load_audio(f)
            # Trim silence
            threshold = 0.02
            non_silent = np.abs(audio) > threshold
            if non_silent.any():
                start = np.argmax(non_silent)
                end = len(audio) - np.argmax(non_silent[::-1])
                audio = audio[start:end]
            audios.append(audio)
        except Exception as e:
            print(f"Warning: Could not load {f}: {e}")
    
    if not audios:
        return np.zeros(TARGET_LENGTH)
    
    # Add small gaps between words (50-150ms)
    concatenated = []
    for i, audio in enumerate(audios):
        concatenated.append(audio)
        if i < len(audios) - 1:
            gap = np.zeros(random.randint(800, 2400))  # 50-150ms gap
            concatenated.append(gap)
    
    concatenated = np.concatenate(concatenated)
    return pad_or_trim(concatenated)

def generate_silence_with_noise(noise_list):
    """Generate silence with background noise only."""
    if not noise_list:
        return np.zeros(TARGET_LENGTH)
    
    noise = random.choice(noise_list)
    if len(noise) < TARGET_LENGTH:
        repeats = (TARGET_LENGTH // len(noise)) + 1
        noise = np.tile(noise, repeats)
    
    start = random.randint(0, len(noise) - TARGET_LENGTH)
    noise_segment = noise[start:start+TARGET_LENGTH]
    
    # Low volume noise
    noise_segment = noise_segment * random.uniform(0.1, 0.3)
    return noise_segment

def extract_random_segment(audio_files):
    """Extract random 1-second segment from longer audio (2-3 concatenated words)."""
    # Concatenate 2-3 words
    num_words = random.randint(2, 3)
    selected = random.sample(audio_files, min(num_words, len(audio_files)))
    
    audios = []
    for f in selected:
        try:
            audio = load_audio(f)
            audios.append(audio)
        except:
            continue
    
    if not audios:
        return np.zeros(TARGET_LENGTH)
    
    concatenated = np.concatenate(audios)
    
    # Extract random 1s segment
    if len(concatenated) > TARGET_LENGTH:
        start = random.randint(0, len(concatenated) - TARGET_LENGTH)
        segment = concatenated[start:start+TARGET_LENGTH]
    else:
        segment = pad_or_trim(concatenated)
    
    return segment

def generate_improved_other_samples():
    """Generate improved 'other' samples."""
    
    print("="*80)
    print("GENERATING IMPROVED 'OTHER' SAMPLES")
    print("="*80)
    
    # Load background noise
    noise_list = load_background_noise()
    
    # Get all word files (excluding 'seven')
    all_word_files = []
    if os.path.exists(CURRENT_OTHER_DIR):
        all_word_files = [os.path.join(CURRENT_OTHER_DIR, f) 
                         for f in os.listdir(CURRENT_OTHER_DIR) 
                         if f.endswith('.wav')]
    
    print(f"Found {len(all_word_files)} word files for generation")
    
    if len(all_word_files) == 0:
        print("ERROR: No word files found in 'other' directory!")
        return
    
    # Create output directory
    os.makedirs(NEW_OTHER_DIR, exist_ok=True)
    
    # Generation plan:
    # - 40% concatenated words (continuous speech)
    # - 20% silence with noise
    # - 30% random segments from longer audio
    # - 10% single words with heavy noise (keep some original)
    
    target_samples = 4000  # Match wake word count
    
    print(f"\nGenerating {target_samples} improved 'other' samples...")
    print(f"  40% ({int(target_samples*0.4)}) - Concatenated words (continuous speech)")
    print(f"  20% ({int(target_samples*0.2)}) - Silence with background noise")
    print(f"  30% ({int(target_samples*0.3)}) - Random segments from longer audio")
    print(f"  10% ({int(target_samples*0.1)}) - Single words with heavy noise\n")
    
    generated_count = 0
    
    # 1. Concatenated words (40%)
    num_concat = int(target_samples * 0.4)
    print(f"[1/4] Generating {num_concat} concatenated word samples...")
    for i in range(num_concat):
        num_words = random.randint(2, 5)  # 2-5 words
        audio = concatenate_words(all_word_files, num_words)
        
        # Add noise sometimes
        if random.random() < 0.7:
            audio = mix_noise(audio, noise_list, snr_db=random.uniform(10, 20))
        
        # Use different speaker IDs (distribute across 500 fake speakers for proper train/val/test split)
        speaker_id = f"concat_{i % 500:04d}"
        filename = f"{speaker_id}_nohash_{i}.wav"
        save_audio(os.path.join(NEW_OTHER_DIR, filename), audio)
        generated_count += 1
        
        if (i + 1) % 200 == 0:
            print(f"  Generated {i+1}/{num_concat}")
    
    # 2. Silence with noise (20%)
    num_silence = int(target_samples * 0.2)
    print(f"\n[2/4] Generating {num_silence} silence + noise samples...")
    for i in range(num_silence):
        audio = generate_silence_with_noise(noise_list)
        speaker_id = f"silence_{i % 300:04d}"
        filename = f"{speaker_id}_nohash_{i}.wav"
        save_audio(os.path.join(NEW_OTHER_DIR, filename), audio)
        generated_count += 1
        
        if (i + 1) % 200 == 0:
            print(f"  Generated {i+1}/{num_silence}")
    
    # 3. Random segments (30%)
    num_segments = int(target_samples * 0.3)
    print(f"\n[3/4] Generating {num_segments} random segment samples...")
    for i in range(num_segments):
        audio = extract_random_segment(all_word_files)
        
        # Add noise
        if random.random() < 0.8:
            audio = mix_noise(audio, noise_list, snr_db=random.uniform(8, 18))
        
        speaker_id = f"segment_{i % 400:04d}"
        filename = f"{speaker_id}_nohash_{i}.wav"
        save_audio(os.path.join(NEW_OTHER_DIR, filename), audio)
        generated_count += 1
        
        if (i + 1) % 200 == 0:
            print(f"  Generated {i+1}/{num_segments}")
    
    # 4. Single words with heavy noise (10%)
    num_single = target_samples - generated_count
    print(f"\n[4/4] Generating {num_single} single word + heavy noise samples...")
    for i in range(num_single):
        word_file = random.choice(all_word_files)
        audio = load_audio(word_file)
        audio = pad_or_trim(audio)
        
        # Heavy noise
        audio = mix_noise(audio, noise_list, snr_db=random.uniform(5, 12))
        
        speaker_id = f"single_{i % 200:04d}"
        filename = f"{speaker_id}_nohash_{i}.wav"
        save_audio(os.path.join(NEW_OTHER_DIR, filename), audio)
        generated_count += 1
        
        if (i + 1) % 200 == 0:
            print(f"  Generated {i+1}/{num_single}")
    
    print(f"\n✅ Generated {generated_count} improved 'other' samples!")
    print(f"📁 Saved to: {NEW_OTHER_DIR}")
    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("="*80)
    print("1. Backup your current 'other' folder:")
    print(f"   mv {CURRENT_OTHER_DIR} {CURRENT_OTHER_DIR}_backup")
    print("\n2. Use the new improved samples:")
    print(f"   mv {NEW_OTHER_DIR} {CURRENT_OTHER_DIR}")
    print("\n3. Retrain your model:")
    print("   python train_custom_dataset.py")
    print("\n4. Test and compare false positive rates!")
    print("="*80)

if __name__ == "__main__":
    generate_improved_other_samples()
