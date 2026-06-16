import torch
from torch import nn

class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
        
        self.fc = nn.Linear(in_features=64, out_features=22528)
        
        
        self.decoder_cnn = nn.Sequential(
            
            nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=16, out_channels=1, kernel_size=3, stride=2, padding=1, output_padding=(1, 0)),
            nn.Sigmoid()
            
        )

    def forward(self, z):
       
       #exand sampled vector into full features
        x = self.fc(z)
        
        #turn flattened vector into a 3D matrix
        x = x.view(-1, 32, 32, 22) 
        
        #return back to single channel
        x = self.decoder_cnn(x)
        
        
        return x