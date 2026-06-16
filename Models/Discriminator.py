import torch 
from torch import nn


class Discriminator(nn.Module):

    
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(negative_slope=0.2),

            nn.Flatten()
        )
        

        #in 22528 flattened vector, outs a single value between 0 and 1
        self.classifier = nn.Sequential(
            nn.Linear(in_features=22528, out_features=1),
            nn.Sigmoid()
        )


    def forward(self, x):
        features = self.cnn(x)
        validity = self.classifier(features)
        return validity