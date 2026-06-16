import torch
import soundfile as sf
from Models.VAE import VAE
from Postprocessing.tensorToWav import tensor_to_wav


model = VAE()


model.load_state_dict(torch.load("Checkpoints/vae_best.pth"))


model.eval()


with torch.no_grad():
    for i in range(5): 
        z_random = torch.randn((1, 64)) 
        
        generated_spectrogram = model.decoder(z_random)
        
        tensor_to_wav(generated_spectrogram, f"unique_drum_{i}.wav")