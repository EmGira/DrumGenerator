from Models.Decoder import Decoder
from Models.Encoder import Encoder
from torch import nn
import torch

class VAE(nn.Module):

    def __init__(self): 
        super().__init__()

        self.encoder = Encoder()
        self.decoder = Decoder()

    def reparameterize(self, mu, log_var):
    
        std = torch.exp(0.5 * log_var) 
    
        noise = torch.randn_like(std) 
            
        z = mu + (noise * std)
        
        return z
    
    def forward(self, x):

        #Compress input into spatial statistics
        mu, log_var = self.encoder(x)
        
        #sample a point in the latent space
        z = self.reparameterize(mu, log_var)
        
        #Reconstruct spectrogram vector from z
        reconstructed_x = self.decoder(z)
        

        return reconstructed_x, mu, log_var