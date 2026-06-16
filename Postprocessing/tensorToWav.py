import librosa
import soundfile as sf
import os
import numpy as np
import matplotlib.pyplot as plt

def tensor_to_wav(tensor, filename_output):
    np_spectrogram = tensor.detach().cpu().numpy()[0, 0, :, :]
    
    out_dir = "./validation_samples"
    os.makedirs(out_dir, exist_ok=True)
    
     
    image_filename = filename_output.replace('.wav', '.png')
    image_path = os.path.join(out_dir, image_filename)
    
    plt.figure(figsize=(10, 4))
    plt.imshow(np_spectrogram, aspect='auto', origin='lower', cmap='magma')
    plt.colorbar(format='%+2.0f')
    plt.title(f"Spectrogram: {filename_output}")
    plt.tight_layout()
    plt.savefig(image_path)
    plt.close()
    
   
    np_spectrogram = (np_spectrogram * 80.0) - 80.0
    
    np_spectrogram = librosa.db_to_power(np_spectrogram)

    sample_rate = 22050
    hop_length = 512 
    n_fft = 2048

    # 2. higher n_iter reduces "quantized" effect
    reconstructed_sample = librosa.feature.inverse.mel_to_audio(
        np_spectrogram, 
        sr=sample_rate, 
        n_fft=n_fft, 
        hop_length=hop_length, 
        n_iter=128 
    )

  
    max_val = np.max(np.abs(reconstructed_sample))
    if max_val > 0:
        reconstructed_sample = reconstructed_sample / max_val * 0.95


    full_path = os.path.join(out_dir, filename_output)
    sf.write(full_path, reconstructed_sample, sample_rate, subtype='FLOAT')
    print(f"Audio saved: {full_path}")