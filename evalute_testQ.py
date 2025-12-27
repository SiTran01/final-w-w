import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from scipy.io import wavfile
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ==========================================
# 1. CONFIG
# ==========================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cpu')  # Quantized model must run on CPU

DATA_ROOT = r"d:\CODEs\DATN\new-traning\datasets"
WAKE_DIR = os.path.join(DATA_ROOT, 'wake')
OTHER_DIR = os.path.join(DATA_ROOT, 'other')
MODEL_PATH = "amazon_int8.pt"

# ==========================================
# 2. MODEL DEFINITION (same as custom_wake_word)
# ==========================================
class CNNBackbone(nn.Module):
	def __init__(self):
		super().__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
			nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
			nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
			nn.AdaptiveAvgPool2d((1, 1))
		)
	def forward(self, x):
		return self.conv(x.unsqueeze(1)).view(x.size(0), -1)

class LSTMBackbone(nn.Module):
	def __init__(self):
		super().__init__()
		self.lstm = nn.LSTM(40, 64, 2, batch_first=True, bidirectional=True)
	def forward(self, x):
		x = x.transpose(1, 2)
		_, (h, _) = self.lstm(x)
		return torch.cat([h[-2], h[-1]], dim=1)

class AmazonGatedModel(nn.Module):
	def __init__(self, num_classes=4):
		super().__init__()
		self.cnn = CNNBackbone()
		self.lstm = LSTMBackbone()
		self.gate_cnn = nn.Linear(128, 128)
		self.gate_lstm = nn.Linear(128, 128)
		self.fc = nn.Linear(256, num_classes)
		self.dropout = nn.Dropout(0.3)
	def forward(self, mfcc, mel):
		c = self.cnn(mel)
		l = self.lstm(mfcc)
		g_c = torch.sigmoid(self.gate_cnn(c))
		g_l = torch.sigmoid(self.gate_lstm(l))
		fused = torch.cat([c * g_c, l * g_l], dim=1)
		return self.fc(self.dropout(fused))

# ==========================================
# 3. GET TEST FILES
# ==========================================
def get_test_files(folder):
	files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.wav')]
	spk_map = {}
	for f in files:
		spk_id = os.path.basename(f).split('_')[0]
		if spk_id not in spk_map: spk_map[spk_id] = []
		spk_map[spk_id].append(f)
	spks = list(spk_map.keys())
	spks.sort()
	random.seed(SEED); random.shuffle(spks)
	te_ids = spks[int(len(spks)*0.85):]
	return [f for i in te_ids for f in spk_map[i]]

# ==========================================
# 4. EVALUATION WITH QUANTIZED MODEL
# ==========================================
def run_evaluation():
	if not os.path.exists(MODEL_PATH):
		print("❌ Model file not found!"); return

	# Load quantized model (same as custom_wake_word)
	model_fp32 = AmazonGatedModel(num_classes=4).to(device)
	model = torch.quantization.quantize_dynamic(
		model_fp32,
		{nn.LSTM, nn.Linear},
		dtype=torch.qint8
	)
	model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
	model.eval()

	mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}).to(device)
	mel_t = T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64).to(device)

	print("⏳ Loading test data...")
	wake_files = get_test_files(WAKE_DIR)
	other_files = get_test_files(OTHER_DIR)
	print(f"✅ Test Set: {len(wake_files)} Wake | {len(other_files)} Noise")

	y_true = []
	y_scores = []

	def get_wake_probability(path):
		try:
			sr, audio = wavfile.read(path)
			audio = torch.from_numpy(audio.astype(np.float32) / 32768.0).unsqueeze(0)
			if audio.size(1) > 16000:
				start = (audio.size(1) - 16000) // 2
				audio = audio[:, start:start+16000]
			else:
				audio = F.pad(audio, (0, 16000 - audio.size(1)))
			mfcc = mfcc_t(audio.to(device))
			mel = mel_t(audio.to(device))
			mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
			mel = (mel - mel.mean()) / (mel.std() + 1e-6)
			with torch.no_grad():
				logits = model(mfcc, mel)
				probs = torch.softmax(logits, dim=1)
				wake_prob = probs[0, 1].item() + probs[0, 2].item() + probs[0, 3].item()
			return wake_prob
		except:
			return 0.0

	print("🚀 Evaluating (Scoring)...")

	for f in tqdm(other_files, desc="Testing Noise"):
		y_true.append(0)
		y_scores.append(get_wake_probability(f))

	for f in tqdm(wake_files, desc="Testing Wake"):
		y_true.append(1)
		y_scores.append(get_wake_probability(f))

	y_pred = [1 if s >= 0.5 else 0 for s in y_scores]
	acc = accuracy_score(y_true, y_pred)

	print("\n" + "="*50)
	print(f"📊 Accuracy (Threshold 0.5): {acc*100:.2f}%")

	plt.figure(figsize=(12, 5))
	plt.subplot(1, 2, 1)
	cm = confusion_matrix(y_true, y_pred)
	target_names = ['Noise', 'Wake Word']
	sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=target_names, yticklabels=target_names)
	plt.title('Confusion Matrix')
	plt.ylabel('Actual')
	plt.xlabel('Predicted')

	plt.subplot(1, 2, 2)
	fpr, tpr, _ = roc_curve(y_true, y_scores)
	roc_auc = auc(fpr, tpr)
	plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.4f}')
	plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
	plt.xlim([0.0, 1.0])
	plt.ylim([0.0, 1.05])
	plt.xlabel('False Positive Rate')
	plt.ylabel('True Positive Rate')
	plt.title('ROC Curve (Quantized Model)')
	plt.legend(loc="lower right")

	plt.tight_layout()
	plt.savefig('final_result_with_roc_int8.png')
	print("✅ Saved: final_result_with_roc_int8.png")
	plt.show()

if __name__ == "__main__":
	run_evaluation()
