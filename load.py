import os
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from dataset import AudioDataset, create_dataloader
from feature_extractor import AudioFeatureExtractor

print("=" * 60)
print("VISUALIZATION: STFT, Log-Mel, MFCC, MFCC+Delta")
print("=" * 60)

os.makedirs("data", exist_ok=True)

extractor = AudioFeatureExtractor(sr=22050, n_mfcc=13)

speech_path = librosa.example('trumpet')
music_path = librosa.example('brahms')

y_speech, sr = librosa.load(speech_path, duration=5, sr=22050)
y_music, _ = librosa.load(music_path, duration=5, sr=22050)

signals = [(y_speech, "Speech"), (y_music, "Music")]

fig, axes = plt.subplots(4, 2, figsize=(14, 12))

images_col_0 = []
images_col_1 = []

for col, (y, label) in enumerate(signals):
    
    D = librosa.stft(y, n_fft=2048, hop_length=512)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    img_stft = librosa.display.specshow(S_db, sr=sr, hop_length=512, x_axis='time', y_axis='hz', ax=axes[0, col])
    axes[0, col].set_title(f'{label}: STFT')
    
    log_mel = extractor.extract_log_mel(y)
    img_mel = librosa.display.specshow(log_mel, sr=sr, hop_length=512, x_axis='time', y_axis='mel', ax=axes[1, col])
    axes[1, col].set_title(f'{label}: Log-Mel')
    
    mfcc_base = extractor.extract_mfcc(y, include_delta=False)
    img_mfcc = librosa.display.specshow(mfcc_base, sr=sr, hop_length=512, x_axis='time', ax=axes[2, col])
    axes[2, col].set_title(f'{label}: MFCC')
    
    mfcc_full = extractor.extract_mfcc(y, include_delta=True)
    img_mfcc_full = librosa.display.specshow(mfcc_full, sr=sr, hop_length=512, x_axis='time', ax=axes[3, col])
    axes[3, col].set_title(f'{label}: MFCC + Delta + Delta-Delta')
    
    if col == 0:
        images_col_0.append(img_stft)
        images_col_0.append(img_mel)
        images_col_0.append(img_mfcc)
        images_col_0.append(img_mfcc_full)
    else:
        images_col_1.append(img_stft)
        images_col_1.append(img_mel)
        images_col_1.append(img_mfcc)
        images_col_1.append(img_mfcc_full)
    
    for row in range(4):
        axes[row, col].label_outer()



plt.tight_layout()
plt.show()

print("\nTesting DataLoader pipeline...")
file_paths = [speech_path, music_path] * 2
labels = [0, 1, 0, 1]
dataloader = create_dataloader(file_paths, labels, batch_size=2, augment=False)
for batch_x, batch_y in dataloader:
    print(f"Batch shape: {batch_x.shape}, Labels: {batch_y.tolist()}")
    break

