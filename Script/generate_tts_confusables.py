"""
Generate phonetically similar words using TTS (Text-to-Speech)
Critical for discriminative training!
"""

import os
import numpy as np
from pathlib import Path
import soundfile as sf

# Try multiple TTS engines
TTS_ENGINE = None

# Try gTTS first (Google TTS - free, good quality)
try:
    from gtts import gTTS
    TTS_ENGINE = 'gtts'
    print("✓ Using gTTS (Google Text-to-Speech)")
except ImportError:
    print("⚠️  gTTS not found. Install: pip install gtts")

# Try pyttsx3 (offline TTS)
if TTS_ENGINE is None:
    try:
        import pyttsx3
        TTS_ENGINE = 'pyttsx3'
        print("✓ Using pyttsx3 (Offline TTS)")
    except ImportError:
        print("⚠️  pyttsx3 not found. Install: pip install pyttsx3")

if TTS_ENGINE is None:
    print("❌ No TTS engine available!")
    print("Install one of:")
    print("  pip install gtts")
    print("  pip install pyttsx3")
    exit(1)

# Configuration
DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
OUTPUT_DIR = os.path.join(DATA_ROOT, "other")

# Phonetically similar words (CRITICAL for reducing FPR!)
CONFUSABLE_WORDS = [
    # Very similar to "seven" (/ˈsɛvən/)
    "heaven",      # /ˈhɛvən/ - only h vs s difference!
    "eleven",      # /ɪˈlɛvən/ - confusable
    "leaven",      # /ˈlɛvən/ - similar
    
    # Similar sounds
    "selling",     # /ˈsɛlɪŋ/ - similar start
    "several",     # /ˈsɛvərəl/ - contains "sev"
    "seventy",     # /ˈsɛvənti/ - contains "seven"
    "seventeen",   # /ˌsɛvənˈtiːn/ - contains "seven"
    
    # Phonetic neighbors
    "sever",       # /ˈsɛvər/
    "seven up",    # Compound
    "seven o'clock",
    
    # Contextual confusables
    "seconds",     # Time context
    "section",     # Similar /sɛ/ start
    "session",
    
    # Common false triggers (from testing)
    "settle",
    "level",
    "devil",
    "beveled",
]

# Variations for diversity
VARIATIONS = [
    "",            # Base word
    "the {}",      # With article
    "{} please",   # Polite
    "is {}",       # In sentence
    "a {}",        # Indefinite article
]

# Number of samples per word
SAMPLES_PER_WORD = 50  # Adjust based on time available

def generate_with_gtts(text, output_path, lang='en', tld='com'):
    """Generate audio using Google TTS."""
    from pydub import AudioSegment
    import tempfile
    import time
    
    # Generate TTS
    tts = gTTS(text=text, lang=lang, tld=tld, slow=False)
    
    # Save to temp mp3
    temp_mp3 = tempfile.NamedTemporaryFile(suffix='.mp3', delete=False)
    temp_name = temp_mp3.name
    temp_mp3.close()  # Close file handle immediately
    
    tts.save(temp_name)
    
    # Convert to wav
    audio = AudioSegment.from_mp3(temp_name)
    
    # Resample to 16kHz mono
    audio = audio.set_frame_rate(16000).set_channels(1)
    
    # Export as wav
    audio.export(output_path, format='wav')
    
    # Cleanup with retry
    max_retries = 3
    for i in range(max_retries):
        try:
            os.unlink(temp_name)
            break
        except Exception:
            time.sleep(0.1)  # Wait 100ms before retry

def generate_with_pyttsx3(text, output_path):
    """Generate audio using pyttsx3 (offline)."""
    import pyttsx3
    
    engine = pyttsx3.init()
    
    # Set properties
    engine.setProperty('rate', 150)  # Speed
    engine.setProperty('volume', 0.9)
    
    # Generate
    engine.save_to_file(text, output_path)
    engine.runAndWait()
    
    # Resample to 16kHz if needed
    import soundfile as sf
    import librosa
    
    audio, sr = sf.read(output_path)
    if sr != 16000:
        audio_resampled = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sf.write(output_path, audio_resampled, 16000)

def add_noise(audio, noise_level=0.005):
    """Add slight noise for variation."""
    noise = np.random.randn(len(audio)) * noise_level
    return audio + noise

def time_stretch(audio, rate=1.0):
    """Slightly speed up or slow down."""
    import librosa
    return librosa.effects.time_stretch(audio, rate=rate)

def pitch_shift(audio, sr=16000, n_steps=0):
    """Shift pitch slightly."""
    import librosa
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

def augment_audio(audio, sr=16000):
    """Apply random augmentation."""
    import random
    
    # Random noise
    if random.random() > 0.5:
        audio = add_noise(audio, noise_level=random.uniform(0.001, 0.005))
    
    # Random time stretch
    if random.random() > 0.5:
        rate = random.uniform(0.95, 1.05)
        audio = time_stretch(audio, rate=rate)
    
    # Random pitch shift
    if random.random() > 0.5:
        n_steps = random.randint(-1, 1)
        if n_steps != 0:
            audio = pitch_shift(audio, sr=sr, n_steps=n_steps)
    
    return audio

def generate_samples():
    """Generate TTS samples for confusable words."""
    print("=" * 80)
    print("Phase 1.2: Generating TTS Confusable Samples")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    total_generated = 0
    
    for word in CONFUSABLE_WORDS:
        print(f"\n📝 Generating: {word}")
        
        samples_generated = 0
        
        for i in range(SAMPLES_PER_WORD):
            # Use variation
            variation_idx = i % len(VARIATIONS)
            text = VARIATIONS[variation_idx].format(word) if '{}' in VARIATIONS[variation_idx] else word
            
            # Output filename
            filename = f"tts_{word.replace(' ', '_')}_{i:04d}.wav"
            output_path = os.path.join(OUTPUT_DIR, filename)
            
            # Skip if exists
            if os.path.exists(output_path):
                samples_generated += 1
                continue
            
            try:
                # Generate TTS
                if TTS_ENGINE == 'gtts':
                    # Vary accent for diversity
                    tlds = ['com', 'co.uk', 'com.au', 'co.in']
                    tld = tlds[i % len(tlds)]
                    generate_with_gtts(text, output_path, tld=tld)
                else:
                    generate_with_pyttsx3(text, output_path)
                
                # Load and augment
                audio, sr = sf.read(output_path)
                
                # Ensure 16kHz
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                    sr = 16000
                
                # Apply augmentation for variation
                if i > 0:  # Keep first sample clean
                    audio = augment_audio(audio, sr=sr)
                
                # Trim to ~1 second (pad or trim)
                target_length = 16000  # 1 second at 16kHz
                if len(audio) < target_length:
                    audio = np.pad(audio, (0, target_length - len(audio)))
                else:
                    # Random crop
                    start = np.random.randint(0, max(1, len(audio) - target_length))
                    audio = audio[start:start+target_length]
                
                # Save augmented version
                sf.write(output_path, audio, 16000)
                
                samples_generated += 1
                
                if (samples_generated) % 10 == 0:
                    print(f"   Generated {samples_generated}/{SAMPLES_PER_WORD}...", end='\r')
                
            except Exception as e:
                print(f"   ⚠️  Error generating {filename}: {e}")
        
        print(f"   ✓ Generated {samples_generated} samples for '{word}'")
        total_generated += samples_generated
    
    print("\n" + "=" * 80)
    print(f"✅ Total TTS samples generated: {total_generated}")
    print(f"✅ Destination: {OUTPUT_DIR}")
    print("=" * 80)

def summarize():
    """Print summary."""
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    if os.path.exists(OUTPUT_DIR):
        other_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.wav')]
        print(f"\n📊 Other folder: {len(other_files)} samples")
        
        # Count TTS vs Speech Commands
        tts_count = len([f for f in other_files if f.startswith('tts_')])
        sc_count = len(other_files) - tts_count
        
        print(f"   - Speech Commands: {sc_count} samples")
        print(f"   - TTS Confusables: {tts_count} samples")
    
    print("\n" + "=" * 80)
    print("✅ Phase 1.2 Complete: TTS Confusables Generated!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Run: python download_podcasts.py (optional, for continuous speech)")
    print("2. Or skip to: python train_discriminative.py")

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
    
    if TTS_ENGINE == 'gtts':
        try:
            from pydub import AudioSegment
        except ImportError:
            missing_deps.append("pydub")
    
    if missing_deps:
        print("❌ Missing dependencies:")
        for dep in missing_deps:
            print(f"   pip install {dep}")
        exit(1)
    
    try:
        generate_samples()
        summarize()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
