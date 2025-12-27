import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines

# Create figure
fig, ax = plt.subplots(1, 1, figsize=(16, 12))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis('off')

# Color scheme
color_input = '#E3F2FD'
color_preprocess = '#FFF3E0'
color_feature = '#F3E5F5'
color_model = '#E8F5E9'
color_fusion = '#FFE0B2'
color_output = '#FFEBEE'
color_arrow = '#424242'

def draw_box(ax, x, y, width, height, text, color, fontsize=10, fontweight='normal'):
    """Draw a rounded box with text"""
    box = FancyBboxPatch((x, y), width, height,
                          boxstyle="round,pad=0.1",
                          edgecolor='black',
                          facecolor=color,
                          linewidth=2)
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text,
            ha='center', va='center',
            fontsize=fontsize, fontweight=fontweight,
            wrap=True)

def draw_arrow(ax, x1, y1, x2, y2, label='', style='->'):
    """Draw an arrow with optional label"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle=style,
                           color=color_arrow,
                           linewidth=2,
                           mutation_scale=20)
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.2, mid_y, label,
                fontsize=8, style='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# ============================================================================
# Title
# ============================================================================
ax.text(5, 13.5, 'WAKE WORD DETECTION SYSTEM ARCHITECTURE',
        ha='center', va='center',
        fontsize=18, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=2))

# ============================================================================
# 1. INPUT LAYER
# ============================================================================
ax.text(5, 12.5, '1. INPUT LAYER', ha='center', fontsize=12, fontweight='bold')

# Audio Sources
draw_box(ax, 0.5, 11.5, 1.8, 0.6, 'Microphone\nReal-time', color_input, fontsize=9)
draw_box(ax, 2.5, 11.5, 1.8, 0.6, 'Dataset Files\n.wav', color_input, fontsize=9)
draw_box(ax, 4.5, 11.5, 1.8, 0.6, 'Audio Buffer\n16kHz', color_input, fontsize=9)

# ============================================================================
# 2. PREPROCESSING
# ============================================================================
ax.text(5, 10.7, '2. PREPROCESSING', ha='center', fontsize=12, fontweight='bold')

# Preprocessing steps
draw_box(ax, 0.5, 9.5, 1.5, 0.8, 'Resample\n16kHz', color_preprocess, fontsize=9)
draw_box(ax, 2.3, 9.5, 1.5, 0.8, 'Normalize\nFloat32', color_preprocess, fontsize=9)
draw_box(ax, 4.1, 9.5, 1.5, 0.8, 'Trim Silence\nThreshold', color_preprocess, fontsize=9)
draw_box(ax, 5.9, 9.5, 1.5, 0.8, 'Pad/Trim\n1 second', color_preprocess, fontsize=9)
draw_box(ax, 7.7, 9.5, 1.5, 0.8, 'Augmentation\n(Training)', color_preprocess, fontsize=9)

# Arrows from input to preprocessing
draw_arrow(ax, 1.4, 11.5, 1.25, 10.3)
draw_arrow(ax, 3.4, 11.5, 3, 10.3)
draw_arrow(ax, 5.4, 11.5, 4.9, 10.3)

# ============================================================================
# 3. FEATURE EXTRACTION
# ============================================================================
ax.text(5, 8.7, '3. FEATURE EXTRACTION', ha='center', fontsize=12, fontweight='bold')

# MFCC Branch
draw_box(ax, 0.5, 7.2, 2, 1, 'MFCC\nExtraction\n(40 coeffs)\nn_fft=512\nhop=160', color_feature, fontsize=9)
draw_arrow(ax, 3, 9.5, 1.5, 8.2, label='Waveform')

# MelSpectrogram Branch
draw_box(ax, 7.5, 7.2, 2, 1, 'MelSpectrogram\nExtraction\n(64 mel bands)\nn_fft=512\nhop=160', color_feature, fontsize=9)
draw_arrow(ax, 6.5, 9.5, 8.5, 8.2, label='Waveform')

# Normalization
draw_box(ax, 0.5, 6, 2, 0.6, 'Z-score\nNormalization', color_feature, fontsize=9)
draw_box(ax, 7.5, 6, 2, 0.6, 'Z-score\nNormalization', color_feature, fontsize=9)
draw_arrow(ax, 1.5, 7.2, 1.5, 6.6)
draw_arrow(ax, 8.5, 7.2, 8.5, 6.6)

# ============================================================================
# 4. MODEL ARCHITECTURES
# ============================================================================
ax.text(5, 5.2, '4. MODEL ARCHITECTURES', ha='center', fontsize=12, fontweight='bold')

# LSTM Branch
draw_box(ax, 0.3, 3.5, 2.4, 1.3, 'LSTM Backbone\n\nBidirectional LSTM\n2 layers, 64 hidden\nInput: (40, time)\nOutput: 128-dim', color_model, fontsize=8)
draw_arrow(ax, 1.5, 6, 1.5, 4.8)

# CNN Branch
draw_box(ax, 7.3, 3.5, 2.4, 1.3, 'CNN Backbone\n\n3 Conv blocks\n32→64→128 filters\nInput: (64, time)\nOutput: 128-dim', color_model, fontsize=8)
draw_arrow(ax, 8.5, 6, 8.5, 4.8)

# ============================================================================
# 5. FUSION LAYER
# ============================================================================
ax.text(5, 2.7, '5. FUSION MECHANISMS', ha='center', fontsize=12, fontweight='bold')

# Gated Fusion (Main)
draw_box(ax, 3.5, 1.3, 3, 1, 'GATED FUSION\n\nGate_LSTM = σ(W_l × LSTM_feat)\nGate_CNN = σ(W_c × CNN_feat)\nFused = [LSTM⊙Gate_l; CNN⊙Gate_c]', color_fusion, fontsize=9, fontweight='bold')
draw_arrow(ax, 2.7, 3.5, 4.5, 2.3, label='128-dim')
draw_arrow(ax, 7.3, 3.5, 5.5, 2.3, label='128-dim')

# Alternative Fusions (smaller boxes)
draw_box(ax, 0.3, 0.5, 1.5, 0.6, 'Feature\nFusion', color_fusion, fontsize=8)
draw_box(ax, 2, 0.5, 1.5, 0.6, 'Decision\nFusion', color_fusion, fontsize=8)

# ============================================================================
# 6. CLASSIFICATION
# ============================================================================
ax.text(5, 0.1, '6. CLASSIFICATION LAYER', ha='center', fontsize=12, fontweight='bold')

draw_box(ax, 3.5, -1.2, 3, 0.8, 'Fully Connected Layer\n256-dim → 2 classes\nSoftmax Activation', color_output, fontsize=9)
draw_arrow(ax, 5, 1.3, 5, -0.4)

# ============================================================================
# 7. OUTPUT
# ============================================================================
ax.text(5, -2, '7. OUTPUT', ha='center', fontsize=12, fontweight='bold')

draw_box(ax, 2.5, -3.2, 2, 0.8, 'Class 0: WAKE\nConfidence', color_output, fontsize=9, fontweight='bold')
draw_box(ax, 6, -3.2, 2, 0.8, 'Class 1: OTHER\nConfidence', color_output, fontsize=9)
draw_arrow(ax, 5, -1.2, 3.5, -2.4)
draw_arrow(ax, 5, -1.2, 7, -2.4)

# ============================================================================
# TRAINING PIPELINE (Right side)
# ============================================================================
ax.text(9.5, 5.2, 'TRAINING', ha='center', fontsize=11, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='black'))

# Dataset split
draw_box(ax, 9, 4.3, 1, 0.5, '70% Train', '#E8F5E9', fontsize=8)
draw_box(ax, 9, 3.7, 1, 0.5, '15% Val', '#FFF3E0', fontsize=8)
draw_box(ax, 9, 3.1, 1, 0.5, '15% Test', '#FFEBEE', fontsize=8)

# Training components
draw_box(ax, 9, 2.3, 1, 0.5, 'CrossEntropy\nLoss', '#FFE0B2', fontsize=8)
draw_box(ax, 9, 1.6, 1, 0.5, 'Adam\nOptimizer', '#E3F2FD', fontsize=8)
draw_box(ax, 9, 0.9, 1, 0.5, '10 Epochs', '#F3E5F5', fontsize=8)

# Model outputs
draw_box(ax, 9, 0, 1, 0.6, 'Save .pth\nExport .onnx', '#E8F5E9', fontsize=8)

# ============================================================================
# DATA AUGMENTATION (Left side)
# ============================================================================
ax.text(0.5, 5.2, 'AUGMENTATION', ha='center', fontsize=10, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='black'))

aug_items = [
    'Time Shift',
    'Random Gain',
    'Background\nNoise Mix',
    'SNR 5-15dB'
]
for i, item in enumerate(aug_items):
    draw_box(ax, 0, 4.3 - i*0.6, 1, 0.5, item, '#FFF3E0', fontsize=8)

# ============================================================================
# LEGEND
# ============================================================================
legend_y = -4
ax.text(5, legend_y, 'SYSTEM SPECIFICATIONS', ha='center', fontsize=11, fontweight='bold')

specs = [
    'Sample Rate: 16kHz | Audio Length: 1 second (16,000 samples)',
    'MFCC: 40 coefficients | MelSpectrogram: 64 mel bands',
    'Model: Gated Fusion LSTM-CNN (256-dim fusion)',
    'Training: 10 epochs, Batch size: 64, Learning rate: 0.001',
    'Performance: 93.17% test accuracy on balanced dataset',
    'Model Size: 1.08 MB (ONNX) | Deployment: Embedded devices, Mobile, PC'
]

for i, spec in enumerate(specs):
    ax.text(5, legend_y - 0.4 - i*0.3, spec,
            ha='center', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

# ============================================================================
# Add corner annotations
# ============================================================================
ax.text(0.1, 13.7, 'Wake Word: "seven"', fontsize=9, style='italic',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue'))
ax.text(9, 13.7, 'Binary Classification', fontsize=9, style='italic',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))

plt.tight_layout()
plt.savefig('system_architecture_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✓ System architecture diagram saved to: system_architecture_diagram.png")

# ============================================================================
# Create Training Flow Diagram
# ============================================================================
fig2, ax2 = plt.subplots(1, 1, figsize=(14, 10))
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 12)
ax2.axis('off')

# Title
ax2.text(5, 11.5, 'TRAINING FLOW DIAGRAM',
         ha='center', va='center',
         fontsize=16, fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=2))

# Stage 1: Data Collection
draw_box(ax2, 1, 10, 3, 0.8, 'STAGE 1: DATA COLLECTION\nwake/ + other/ folders\n8,282 audio files', '#E3F2FD', fontsize=9, fontweight='bold')

# Stage 2: Data Preparation
draw_box(ax2, 6, 10, 3, 0.8, 'STAGE 2: DATA SPLIT\n70% Train | 15% Val | 15% Test\nRandom shuffle', '#FFF3E0', fontsize=9, fontweight='bold')
draw_arrow(ax2, 4, 10.4, 6, 10.4)

# Stage 3: Preprocessing
draw_box(ax2, 1, 8.5, 3, 1, 'STAGE 3: PREPROCESSING\n• Resample 16kHz\n• Normalize to float32\n• Pad/Trim to 1 second\n• Data Augmentation', '#F3E5F5', fontsize=8, fontweight='bold')
draw_arrow(ax2, 2.5, 10, 2.5, 9.5)

# Stage 4: Feature Extraction
draw_box(ax2, 6, 8.5, 3, 1, 'STAGE 4: FEATURES\n• MFCC (40 coeffs)\n• MelSpectrogram (64 bands)\n• Z-score Normalization', '#E8F5E9', fontsize=8, fontweight='bold')
draw_arrow(ax2, 7.5, 10, 7.5, 9.5)

# Stage 5: Model Training
draw_box(ax2, 3.5, 6.8, 3, 1.2, 'STAGE 5: TRAINING\n4 Models × 10 Epochs\n• CNN Model\n• LSTM Model\n• Feature Fusion\n• Gated Fusion', '#FFE0B2', fontsize=8, fontweight='bold')
draw_arrow(ax2, 2.5, 8.5, 4, 8)
draw_arrow(ax2, 7.5, 8.5, 6, 8)

# Stage 6: Evaluation
draw_box(ax2, 1, 5, 3, 0.8, 'STAGE 6: VALIDATION\nMonitor Val Accuracy\nEarly stopping', '#FFEBEE', fontsize=8, fontweight='bold')
draw_arrow(ax2, 5, 6.8, 2.5, 5.8)

# Stage 7: Testing
draw_box(ax2, 6, 5, 3, 0.8, 'STAGE 7: TESTING\nTest on unseen 15%\nFinal accuracy: 93.17%', '#E8F5E9', fontsize=8, fontweight='bold')
draw_arrow(ax2, 5, 6.8, 7.5, 5.8)

# Stage 8: Decision Fusion
draw_box(ax2, 3.5, 3.5, 3, 0.8, 'STAGE 8: ENSEMBLE\nDecision Fusion (α=0.6)\nCombine CNN + LSTM', '#F3E5F5', fontsize=8, fontweight='bold')
draw_arrow(ax2, 2.5, 5, 4.5, 4.3)
draw_arrow(ax2, 7.5, 5, 5.5, 4.3)

# Stage 9: Export
draw_box(ax2, 3.5, 2, 3, 0.8, 'STAGE 9: EXPORT\n.pth (PyTorch)\n.onnx (Production)', '#FFE0B2', fontsize=9, fontweight='bold')
draw_arrow(ax2, 5, 3.5, 5, 2.8)

# Stage 10: Deployment
draw_box(ax2, 1.5, 0.5, 2.5, 0.8, 'Real-time\nTesting', '#E3F2FD', fontsize=9)
draw_box(ax2, 6, 0.5, 2.5, 0.8, 'Embedded\nDeployment', '#E8F5E9', fontsize=9)
draw_arrow(ax2, 5, 2, 3, 0.9)
draw_arrow(ax2, 5, 2, 7.25, 0.9)

# Add metrics boxes
draw_box(ax2, 0.2, 3, 1, 1.2, 'METRICS\n\n• Accuracy\n• Loss\n• Precision\n• Recall', 'lightyellow', fontsize=8)
draw_box(ax2, 8.8, 3, 1, 1.2, 'OUTPUTS\n\n• Models\n• Plots\n• Logs', 'lightgreen', fontsize=8)

plt.tight_layout()
plt.savefig('training_flow_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Training flow diagram saved to: training_flow_diagram.png")

# ============================================================================
# Create Model Architecture Detail
# ============================================================================
fig3, ax3 = plt.subplots(1, 1, figsize=(12, 10))
ax3.set_xlim(0, 10)
ax3.set_ylim(0, 12)
ax3.axis('off')

# Title
ax3.text(5, 11.5, 'GATED FUSION MODEL - DETAILED ARCHITECTURE',
         ha='center', va='center',
         fontsize=14, fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=2))

# Input
draw_box(ax3, 4, 10.5, 2, 0.5, 'Audio Input (16kHz, 1s)', '#E3F2FD', fontsize=9)

# Feature branches
draw_box(ax3, 1, 9.2, 2.5, 0.6, 'MFCC (40, 100)', '#F3E5F5', fontsize=9)
draw_box(ax3, 6.5, 9.2, 2.5, 0.6, 'Mel (64, 100)', '#F3E5F5', fontsize=9)
draw_arrow(ax3, 4.5, 10.5, 2.25, 9.8)
draw_arrow(ax3, 5.5, 10.5, 7.75, 9.8)

# LSTM Path
draw_box(ax3, 0.75, 7.8, 3, 0.8, 'Transpose (100, 40)', '#E8F5E9', fontsize=8)
draw_box(ax3, 0.75, 6.8, 3, 0.8, 'BiLSTM Layer 1\n64 hidden × 2', '#E8F5E9', fontsize=8)
draw_box(ax3, 0.75, 5.8, 3, 0.8, 'BiLSTM Layer 2\n64 hidden × 2', '#E8F5E9', fontsize=8)
draw_box(ax3, 0.75, 4.8, 3, 0.6, 'Concat [h_fwd; h_bwd]\n128-dim', '#E8F5E9', fontsize=8)
draw_arrow(ax3, 2.25, 9.2, 2.25, 8.6)
draw_arrow(ax3, 2.25, 7.8, 2.25, 7.6)
draw_arrow(ax3, 2.25, 6.8, 2.25, 6.6)
draw_arrow(ax3, 2.25, 5.8, 2.25, 5.4)

# CNN Path
draw_box(ax3, 6.25, 7.8, 3, 0.8, 'Conv2D(1→32) + BN + ReLU\nPool(2)', '#E8F5E9', fontsize=8)
draw_box(ax3, 6.25, 6.8, 3, 0.8, 'Conv2D(32→64) + BN + ReLU\nPool(2)', '#E8F5E9', fontsize=8)
draw_box(ax3, 6.25, 5.8, 3, 0.8, 'Conv2D(64→128) + BN + ReLU\nPool(2)', '#E8F5E9', fontsize=8)
draw_box(ax3, 6.25, 4.8, 3, 0.6, 'AdaptiveAvgPool(1,1)\n128-dim', '#E8F5E9', fontsize=8)
draw_arrow(ax3, 7.75, 9.2, 7.75, 8.6)
draw_arrow(ax3, 7.75, 7.8, 7.75, 7.6)
draw_arrow(ax3, 7.75, 6.8, 7.75, 6.6)
draw_arrow(ax3, 7.75, 5.8, 7.75, 5.4)

# Gating mechanism
draw_box(ax3, 0.75, 3.5, 3, 0.8, 'Gate_LSTM = σ(W_l × feat)\nGated = feat ⊙ gate\n128-dim', '#FFE0B2', fontsize=8, fontweight='bold')
draw_box(ax3, 6.25, 3.5, 3, 0.8, 'Gate_CNN = σ(W_c × feat)\nGated = feat ⊙ gate\n128-dim', '#FFE0B2', fontsize=8, fontweight='bold')
draw_arrow(ax3, 2.25, 4.8, 2.25, 4.3)
draw_arrow(ax3, 7.75, 4.8, 7.75, 4.3)

# Concatenation
draw_box(ax3, 3.5, 2.2, 3, 0.6, 'Concatenate\n[LSTM_gated; CNN_gated]\n256-dim', '#F3E5F5', fontsize=9, fontweight='bold')
draw_arrow(ax3, 2.25, 3.5, 4.5, 2.8)
draw_arrow(ax3, 7.75, 3.5, 5.5, 2.8)

# Classification
draw_box(ax3, 3.5, 1, 3, 0.6, 'Fully Connected\n256 → 2', '#FFEBEE', fontsize=9)
draw_arrow(ax3, 5, 2.2, 5, 1.6)

# Output
draw_box(ax3, 3.5, 0.1, 3, 0.5, 'Softmax → [P(wake), P(other)]', '#E3F2FD', fontsize=9, fontweight='bold')
draw_arrow(ax3, 5, 1, 5, 0.6)

# Parameter count
info_text = 'Total Parameters: ~180K\nTrainable: ~180K\nModel Size: 1.08 MB (ONNX)'
ax3.text(9.5, 6, info_text, fontsize=9,
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='black'),
         verticalalignment='center')

# Add legend
legend_text = '⊙ : Element-wise multiplication\nσ : Sigmoid activation\nBN : Batch Normalization'
ax3.text(0.5, 1, legend_text, fontsize=8,
         bbox=dict(boxstyle='round,pad=0.4', facecolor='lightgray'),
         verticalalignment='top')

plt.tight_layout()
plt.savefig('model_architecture_detail.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Model architecture detail saved to: model_architecture_detail.png")

print("\n" + "="*80)
print("All system diagrams created successfully!")
print("="*80)
print("\nGenerated files:")
print("1. system_architecture_diagram.png - Complete system overview")
print("2. training_flow_diagram.png - Training pipeline flow")
print("3. model_architecture_detail.png - Gated Fusion model details")
