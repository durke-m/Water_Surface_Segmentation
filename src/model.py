import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.models.segmentation.deeplabv3 import DeepLabHead

class DeepLab(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(DeepLab, self).__init__()
        
        # 1. Load the official architecture (No pre-trained weights to keep the test fair!)
        self.model = deeplabv3_resnet50(weights=None)
        
        # 2. DeepLab's ResNet50 backbone outputs 2048 features. 
        # We replace the default 21-class head with our custom 1-class head for water.
        self.model.classifier = DeepLabHead(2048, out_channels)

    def forward(self, x):
        # DeepLab outputs a dictionary with 'out' and 'aux'. We only need 'out'.
        return self.model(x)['out']