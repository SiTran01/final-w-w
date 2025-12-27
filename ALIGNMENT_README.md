# Ground Truth Alignment Generation

## Overview
This implements Amazon's approach for precise wake word boundary detection using ground truth alignments.

## Why Ground Truth Alignments?

**Problem:** Fixed offsets [0.2, 0.8] assume wake word is always centered
- Model learns to predict fixed timestamps (200ms start, 800ms end)
- Doesn't generalize to real-world where wake word can be anywhere

**Solution:** Energy-based VAD to find actual wake word boundaries
- Each training sample gets precise start/end timestamps
- Model learns to predict actual boundaries, not fixed positions
- Aligns with Amazon's paper methodology

## Workflow

### 1. Generate Alignments
```bash
python generate_alignments.py
```

This will:
- Analyze all wake word files in `datasets/wake/`
- Detect speech boundaries using energy-based VAD
- Save alignments to `datasets/wake_alignments.json`
- Generate sample visualizations in `datasets/alignment_visualizations/`

### 2. Train with Ground Truth
```bash
python train_custom_dataset.py
```

Training will automatically:
- Load alignments from `wake_alignments.json`
- Use ground truth offsets for wake word samples
- Fall back to augmentation-based offsets if alignment unavailable

### 3. Verify Alignments

Check visualizations in `datasets/alignment_visualizations/`:
- Green line = detected start
- Red line = detected end
- Yellow area = wake word region

Adjust `ENERGY_THRESHOLD` in `generate_alignments.py` if boundaries are incorrect.

## Expected Improvements

With ground truth alignments:
- ✅ Regression head predicts actual timestamps (not fixed 200ms/800ms)
- ✅ Better generalization to different wake word positions
- ✅ More accurate timing in real-time detection
- ✅ Closer to Amazon's production-grade approach

## Alignment Format

`wake_alignments.json`:
```json
{
  "004ae714_nohash_0.wav": {
    "start_sample": 1234,
    "end_sample": 9876,
    "start_offset": 0.077,
    "end_offset": 0.617,
    "duration": 0.540,
    "sample_rate": 16000,
    "total_samples": 16000
  }
}
```

## Tuning VAD Parameters

If alignments are too tight or too loose:

**Edit `generate_alignments.py`:**
```python
ENERGY_THRESHOLD = 0.02      # Lower = more sensitive (wider boundaries)
MIN_SILENCE_DURATION = 0.1   # Minimum silence around wake word
MIN_SPEECH_DURATION = 0.2    # Minimum wake word duration
```

**Regenerate:**
```bash
python generate_alignments.py
```

## Amazon Paper Reference

This implements the alignment strategy from:
- "Precise wake word boundary detection for improved streaming recognition"
- Uses energy-based VAD similar to Amazon's production system
- Ground truth labels enable accurate regression head training

## Next Steps

After training with alignments:
1. Test on real audio: `python test_realtime.py`
2. Compare start/end predictions with previous model
3. Expect more varied timestamps (not always ~200ms/800ms)
