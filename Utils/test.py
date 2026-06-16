import librosa
import os
import numpy as np
import matplotlib.pyplot as plt 

path = "./dataset/kick/Bass Sample 1.wav"


y, sr = librosa.load(path)

S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)   
S_db = librosa.power_to_db(S, ref=np.max) #matrix:   n_mels x timpe_steps (128x87)



plt.figure(figsize=(10, 4))
plt.imshow(S_db, aspect='auto', origin='lower', cmap='magma')
plt.colorbar(format='%+2.0f')
plt.title(f"Spectrogram: {path}")
plt.tight_layout()
plt.savefig("./")
plt.close()


