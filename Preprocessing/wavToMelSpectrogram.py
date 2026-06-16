import librosa
import os
import numpy as np
import matplotlib.pyplot as plt 
import sys


path = sys.argv[1]
# output_path = sys.argv[2]
# os.makedirs(output_path, exist_ok = True)

for root, dirs, files in os.walk(path):
    for file in files:
       
        if not file.endswith('.wav'):
            continue
        file_path = os.path.join(root, file)
        
        try:
            y, sr = librosa.load(file_path)
            print(sr)
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)   
            S_db = librosa.power_to_db(S, ref=np.max) #matrix:   n_mels x timpe_steps (128x87)

            save_filename = file.replace(".wav", "_mel.npy")
            
        
            subfolder = os.path.relpath(root, path) 
            
           
            out_dir = os.path.join("./dataset_mel", subfolder)
            os.makedirs(out_dir, exist_ok=True)
            save_path = os.path.join(out_dir, save_filename)

            np.save(save_path, S_db) 

            print(f"converted: {save_path}")
            
        except Exception as e:
            print(f"loading {file}: {e}")