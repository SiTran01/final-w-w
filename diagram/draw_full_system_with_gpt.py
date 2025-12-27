"""
Draw complete voice assistant system architecture with GPT integration
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines

# Create figure with better spacing
fig, ax = plt.subplots(figsize=(14, 22))
ax.set_xlim(0, 10)
ax.set_ylim(0, 26)
ax.axis('off')

# Define colors
color_audio = '#E3F2FD'  # Light blue
color_wake = '#FFF9C4'   # Light yellow
color_stt = '#F3E5F5'    # Light purple
color_gpt = '#FFE0B2'    # Light orange
color_tts = '#E8F5E9'    # Light green
color_output = '#FCE4EC' # Light pink

# Title
ax.text(5, 25.5, 'Voice Assistant System Architecture with GPT-4', 
        ha='center', va='center', fontsize=20, fontweight='bold')
ax.text(5, 24.8, 'Custom Wake Word Detection + Speech Recognition + ChatGPT + Text-to-Speech',
        ha='center', va='center', fontsize=12, style='italic', color='gray')

# ============================================================================
# 1. AUDIO INPUT
# ============================================================================
y_start = 23

# Audio Input
rect_audio = FancyBboxPatch((3.5, y_start), 3, 0.8, 
                            boxstyle="round,pad=0.1", 
                            edgecolor='#1976D2', facecolor=color_audio, linewidth=2)
ax.add_patch(rect_audio)
ax.text(5, y_start+0.4, '🎤 AUDIO INPUT', ha='center', va='center', fontsize=12, fontweight='bold')
ax.text(5, y_start+0.1, 'Microphone Stream (16kHz)', ha='center', va='center', fontsize=9)

# ============================================================================
# 2. WAKE WORD DETECTION MODULE
# ============================================================================
y_wake = 20

# Main box
rect_wake = FancyBboxPatch((0.5, y_wake-1.5), 9, 2, 
                          boxstyle="round,pad=0.15", 
                          edgecolor='#F57C00', facecolor=color_wake, linewidth=3)
ax.add_patch(rect_wake)
ax.text(5, y_wake+0.3, '⚡ CUSTOM WAKE WORD DETECTION', 
        ha='center', va='center', fontsize=13, fontweight='bold')

# Preprocessing
rect_preproc = FancyBboxPatch((1, y_wake-0.3), 1.8, 0.5, 
                             boxstyle="round,pad=0.05",
                             edgecolor='#F57C00', facecolor='white', linewidth=1.5)
ax.add_patch(rect_preproc)
ax.text(1.9, y_wake+0.05, 'Audio Buffer\n(1 second)', ha='center', va='center', fontsize=8)

# Features
rect_feat1 = FancyBboxPatch((3.2, y_wake-0.3), 1.3, 0.5,
                           boxstyle="round,pad=0.05",
                           edgecolor='#F57C00', facecolor='white', linewidth=1.5)
ax.add_patch(rect_feat1)
ax.text(3.85, y_wake+0.05, 'MFCC\n(40 coeffs)', ha='center', va='center', fontsize=8)

rect_feat2 = FancyBboxPatch((4.8, y_wake-0.3), 1.3, 0.5,
                           boxstyle="round,pad=0.05",
                           edgecolor='#F57C00', facecolor='white', linewidth=1.5)
ax.add_patch(rect_feat2)
ax.text(5.45, y_wake+0.05, 'MelSpec\n(64 bands)', ha='center', va='center', fontsize=8)

# Model
rect_model = FancyBboxPatch((6.5, y_wake-0.3), 2.5, 0.5,
                           boxstyle="round,pad=0.05",
                           edgecolor='#F57C00', facecolor='white', linewidth=1.5)
ax.add_patch(rect_model)
ax.text(7.75, y_wake+0.05, 'Gated Fusion LSTM-CNN\nConfidence > 95%', 
        ha='center', va='center', fontsize=8)

# Detection result
rect_result = FancyBboxPatch((1, y_wake-1.1), 8, 0.4,
                            boxstyle="round,pad=0.05",
                            edgecolor='#FF6F00', facecolor='#FFF3E0', linewidth=2)
ax.add_patch(rect_result)
ax.text(5, y_wake-0.9, '✓ Wake Word "seven" Detected', 
        ha='center', va='center', fontsize=10, fontweight='bold', color='#E65100')

# Arrow from audio to wake
arrow1 = FancyArrowPatch((5, y_start), (5, y_wake+0.5),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='#1976D2')
ax.add_patch(arrow1)

# ============================================================================
# 3. AUDIO RECORDING
# ============================================================================
y_record = 17

rect_record = FancyBboxPatch((2, y_record), 6, 0.7,
                            boxstyle="round,pad=0.1",
                            edgecolor='#1976D2', facecolor=color_audio, linewidth=2)
ax.add_patch(rect_record)
ax.text(5, y_record+0.35, '🔴 RECORDING USER COMMAND (4 seconds)', 
        ha='center', va='center', fontsize=11, fontweight='bold')

# Arrow
arrow2 = FancyArrowPatch((5, y_wake-1.5), (5, y_record+0.7),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='#F57C00')
ax.add_patch(arrow2)

# ============================================================================
# 4. SPEECH-TO-TEXT (Whisper API)
# ============================================================================
y_stt = 15

rect_stt = FancyBboxPatch((1.5, y_stt-0.8), 7, 1.3,
                         boxstyle="round,pad=0.15",
                         edgecolor='#7B1FA2', facecolor=color_stt, linewidth=3)
ax.add_patch(rect_stt)
ax.text(5, y_stt+0.3, '🎯 SPEECH-TO-TEXT (OpenAI Whisper API)', 
        ha='center', va='center', fontsize=12, fontweight='bold')

# Details
rect_whisper = FancyBboxPatch((2, y_stt-0.5), 6, 0.5,
                             boxstyle="round,pad=0.05",
                             edgecolor='#7B1FA2', facecolor='white', linewidth=1.5)
ax.add_patch(rect_whisper)
ax.text(5, y_stt-0.25, 'API: openai.Audio.transcribe(model="whisper-1")\nOutput: User text query', 
        ha='center', va='center', fontsize=9)

# Arrow
arrow3 = FancyArrowPatch((5, y_record), (5, y_stt+0.5),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='#1976D2')
ax.add_patch(arrow3)

# ============================================================================
# 5. FUNCTION PARSER
# ============================================================================
y_parser = 12.5

rect_parser = FancyBboxPatch((1.5, y_parser-0.6), 7, 1,
                            boxstyle="round,pad=0.1",
                            edgecolor='#0288D1', facecolor='#E1F5FE', linewidth=2)
ax.add_patch(rect_parser)
ax.text(5, y_parser+0.15, '🔍 FUNCTION PARSER & EXECUTION', 
        ha='center', va='center', fontsize=11, fontweight='bold')

rect_func = FancyBboxPatch((2, y_parser-0.4), 6, 0.4,
                          boxstyle="round,pad=0.05",
                          edgecolor='#0288D1', facecolor='white', linewidth=1)
ax.add_patch(rect_func)
ax.text(5, y_parser-0.2, 'Check for: set_timer(), set_alarm(), etc.', 
        ha='center', va='center', fontsize=8)

# Arrow
arrow4 = FancyArrowPatch((5, y_stt-0.8), (5, y_parser+0.4),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='#7B1FA2')
ax.add_patch(arrow4)

# ============================================================================
# 6. CHATGPT API
# ============================================================================
y_gpt = 9.5

rect_gpt_main = FancyBboxPatch((0.5, y_gpt-1.8), 9, 2.3,
                              boxstyle="round,pad=0.15",
                              edgecolor='#E65100', facecolor=color_gpt, linewidth=3)
ax.add_patch(rect_gpt_main)
ax.text(5, y_gpt+0.3, '🤖 CHATGPT-4 CONVERSATION', 
        ha='center', va='center', fontsize=13, fontweight='bold')

# System prompt
rect_sys = FancyBboxPatch((1, y_gpt-0.3), 8, 0.5,
                         boxstyle="round,pad=0.05",
                         edgecolor='#E65100', facecolor='white', linewidth=1.5)
ax.add_patch(rect_sys)
ax.text(5, y_gpt-0.05, 'System Prompt: "You are Monday, a helpful voice assistant..."', 
        ha='center', va='center', fontsize=8, style='italic')

# Context management
rect_context = FancyBboxPatch((1, y_gpt-0.9), 3.8, 0.45,
                             boxstyle="round,pad=0.05",
                             edgecolor='#E65100', facecolor='white', linewidth=1.5)
ax.add_patch(rect_context)
ax.text(2.9, y_gpt-0.675, 'Conversation History\n(last 5 messages)', 
        ha='center', va='center', fontsize=8)

# API call
rect_api = FancyBboxPatch((5.2, y_gpt-0.9), 3.8, 0.45,
                         boxstyle="round,pad=0.05",
                         edgecolor='#E65100', facecolor='white', linewidth=1.5)
ax.add_patch(rect_api)
ax.text(7.1, y_gpt-0.675, 'GPT-4 API Call\nmodel="gpt-4"', 
        ha='center', va='center', fontsize=8)

# Response
rect_response = FancyBboxPatch((1, y_gpt-1.55), 8, 0.5,
                              boxstyle="round,pad=0.05",
                              edgecolor='#FF6F00', facecolor='#FFF3E0', linewidth=2)
ax.add_patch(rect_response)
ax.text(5, y_gpt-1.3, 'GPT Response: Natural language answer', 
        ha='center', va='center', fontsize=9, fontweight='bold', color='#E65100')

# Arrow from parser
arrow5 = FancyArrowPatch((5, y_parser-0.6), (5, y_gpt+0.5),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='#0288D1')
ax.add_patch(arrow5)
ax.text(5.5, y_parser-1.2, 'If not a function', fontsize=8, color='gray', style='italic')

# ============================================================================
# 7. TEXT-TO-SPEECH (ElevenLabs API)
# ============================================================================
y_tts = 6.5

rect_tts = FancyBboxPatch((1.5, y_tts-0.8), 7, 1.3,
                         boxstyle="round,pad=0.15",
                         edgecolor='#388E3C', facecolor=color_tts, linewidth=3)
ax.add_patch(rect_tts)
ax.text(5, y_tts+0.3, '🔊 TEXT-TO-SPEECH (ElevenLabs API)', 
        ha='center', va='center', fontsize=12, fontweight='bold')

# Details
rect_eleven = FancyBboxPatch((2, y_tts-0.5), 6, 0.5,
                            boxstyle="round,pad=0.05",
                            edgecolor='#388E3C', facecolor='white', linewidth=1.5)
ax.add_patch(rect_eleven)
ax.text(5, y_tts-0.25, 'API: elevenlabs.generate(text, voice="Monday")\nOutput: Audio file (.mp3)', 
        ha='center', va='center', fontsize=9)

# Arrow
arrow6 = FancyArrowPatch((5, y_gpt-1.8), (5, y_tts+0.5),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='#E65100')
ax.add_patch(arrow6)

# ============================================================================
# 8. AUDIO PLAYBACK
# ============================================================================
y_play = 4.5

rect_play = FancyBboxPatch((2, y_play), 6, 0.7,
                          boxstyle="round,pad=0.1",
                          edgecolor='#C2185B', facecolor=color_output, linewidth=2)
ax.add_patch(rect_play)
ax.text(5, y_play+0.35, '▶️ AUDIO PLAYBACK (pygame.mixer)', 
        ha='center', va='center', fontsize=11, fontweight='bold')

# Arrow
arrow7 = FancyArrowPatch((5, y_tts-0.8), (5, y_play+0.7),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='#388E3C')
ax.add_patch(arrow7)

# ============================================================================
# 9. LOOP BACK
# ============================================================================

# Arrow back to wake word detection
arrow_loop = FancyArrowPatch((8, y_play+0.35), (9, y_play+0.35),
                            arrowstyle='->', mutation_scale=20, 
                            linewidth=2, color='gray', linestyle='--',
                            connectionstyle="arc3,rad=.5")
ax.add_patch(arrow_loop)

arrow_loop2 = FancyArrowPatch((9, y_play+0.35), (9, y_wake),
                             arrowstyle='->', mutation_scale=20, 
                             linewidth=2, color='gray', linestyle='--')
ax.add_patch(arrow_loop2)

ax.text(9.3, y_wake+6, 'Loop\nBack', ha='center', va='center', 
        fontsize=9, color='gray', style='italic', rotation=270)

# ============================================================================
# 10. DATA FLOW LEGEND
# ============================================================================
y_legend = 3

ax.text(5, y_legend+0.8, 'DATA FLOW & MODULES', 
        ha='center', va='center', fontsize=12, fontweight='bold')

# Module boxes
modules = [
    ('Wake Word', color_wake, 0.5),
    ('Audio I/O', color_audio, 2),
    ('STT', color_stt, 3.5),
    ('GPT-4', color_gpt, 5),
    ('TTS', color_tts, 6.5),
    ('Output', color_output, 8)
]

for name, color, x_pos in modules:
    rect = FancyBboxPatch((x_pos, y_legend), 1.2, 0.4,
                         boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color, linewidth=1)
    ax.add_patch(rect)
    ax.text(x_pos+0.6, y_legend+0.2, name, ha='center', va='center', fontsize=8)

# ============================================================================
# 11. KEY FEATURES
# ============================================================================
y_features = 1.3

features_box = FancyBboxPatch((0.5, y_features-1.2), 9, 1.5,
                             boxstyle="round,pad=0.1",
                             edgecolor='#424242', facecolor='#FAFAFA', linewidth=2)
ax.add_patch(features_box)

ax.text(5, y_features+0.15, '⭐ KEY SYSTEM FEATURES', 
        ha='center', va='center', fontsize=11, fontweight='bold')

features_text = """
• Custom wake word "seven" with 93%+ accuracy (Gated Fusion LSTM-CNN)
• Real-time streaming audio processing with VAD (Voice Activity Detection)
• OpenAI Whisper for accurate speech recognition
• GPT-4 conversation with context memory (5 messages history)
• ElevenLabs neural TTS for natural voice synthesis
• Function calling support (timer, alarm, weather, etc.)
• Continuous loop with low latency (<2s response time)
"""

ax.text(5, y_features-0.45, features_text, 
        ha='center', va='center', fontsize=8, family='monospace')

# ============================================================================
# 12. TECHNICAL SPECS
# ============================================================================
y_specs = 0.3

specs_text = "Tech Stack: Python 3.8+ | PyTorch | PyAudio | OpenAI API | ElevenLabs API | pygame"
ax.text(5, y_specs, specs_text, 
        ha='center', va='center', fontsize=8, style='italic', color='gray')

# Save figure
plt.tight_layout()
plt.savefig('diagram/full_system_architecture_with_gpt.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✅ Saved: diagram/full_system_architecture_with_gpt.png")

plt.show()
