import librosa
import soundfile as sf
import os
import numpy as np


input_folder = "./dataset/kick"
output_folder = "./augmented_kicks"

os.makedirs(output_folder, exist_ok=True)


wav_files = [f for f in os.listdir(input_folder) if f.endswith('.wav')]

for file in wav_files:
    file_path = os.path.join(input_folder, file)
    nome_base = file.replace('.wav', '')
    
    try:
    
        y, sr = librosa.load(file_path, sr=22050)
   
        sf.write(os.path.join(output_folder, f"{nome_base}_orig.wav"), y, sr)
        
  
        y_pitch_up = librosa.effects.pitch_shift(y, sr=sr, n_steps=1.5)
        sf.write(os.path.join(output_folder, f"{nome_base}_pitch_up.wav"), y_pitch_up, sr)
        

        y_pitch_down = librosa.effects.pitch_shift(y, sr=sr, n_steps=-1.5)
        sf.write(os.path.join(output_folder, f"{nome_base}_pitch_down.wav"), y_pitch_down, sr)

        y_fast = librosa.effects.time_stretch(y, rate=1.1)
        sf.write(os.path.join(output_folder, f"{nome_base}_fast.wav"), y_fast, sr)
        

        y_slow = librosa.effects.time_stretch(y, rate=0.9)
        sf.write(os.path.join(output_folder, f"{nome_base}_slow.wav"), y_slow, sr)

        y_mix = librosa.effects.time_stretch(y_pitch_down, rate=0.9)
        sf.write(os.path.join(output_folder, f"{nome_base}_mix.wav"), y_mix, sr)

    except Exception as e:
        print(f"Errore con {file}: {e}")

# Conta il risultato finale
final_files = os.listdir(output_folder)
print(f"Augmented data to {len(final_files)} samples.")