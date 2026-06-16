import os
import torch
import numpy as np
from torch.utils.data import Dataset

class DrumDataset(Dataset):
    def __init__(self, root_dir = "./augmented_dataset"):

        self.files = []
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if file.endswith('.npy'):
                    
                    self.files.append(os.path.join(root, file))
        
        print(f"@@DATALOADER: found {len(self.files)}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        spectrogram = np.load(self.files[idx])
        target_width = 87 
        current_width = spectrogram.shape[1]


        if current_width > target_width:
            spectrogram = spectrogram[:, :target_width]
            
        elif current_width < target_width:
            pad_width = target_width - current_width
            silence_value = spectrogram.min() 
            spectrogram = np.pad(spectrogram, ((0, 0), (0, pad_width)), mode='constant', constant_values=silence_value)
        
        
        tensor = torch.tensor(spectrogram, dtype=torch.float32)

        min_val = tensor.min()
        max_val = tensor.max()
        if max_val - min_val > 0:
            tensor = (tensor - min_val) / (max_val - min_val)

        #the dataloader will add the extra batch dim...
        tensor = tensor.unsqueeze(0) 

        
        return tensor


