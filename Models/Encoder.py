import torch
from torch import nn

class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__() 

        self.cnn_layers = nn.Sequential(
            
            #in: (1, 128, 87)
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=2, padding=1),  #(16, 64, 44)
            nn.ReLU(),
            
            
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1), #(32, 32, 22)
            nn.ReLU(),
            
            nn.Flatten()  # 32×32×22=22528
        )
        
       
        self.fc_mu = nn.Linear(in_features=22528, out_features=64)    # Mean
        self.fc_sigma = nn.Linear(in_features=22528, out_features=64) # Variance

        
        

    def forward(self, x):
      
        x = self.cnn_layers(x)
 
        mu = self.fc_mu(x)
        sigma = self.fc_sigma(x)
        
        return mu, sigma