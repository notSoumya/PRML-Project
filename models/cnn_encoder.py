import torch.nn as nn
import torchvision.models as models

class CNNEncoder(nn.Module):
    def __init__(self):
        super(CNNEncoder, self).__init__()
        resnet = models.resnet18(pretrained=True)
        # removes last line as last layer of resnet is classification but we want only extraction
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
    
    #how data flows through model
    def forward(self, x):
        #extract features
        features = self.feature_extractor(x)
        #batch size as we need 1d vector for fully connected layers
        features = features.view(features.size(0), -1)
        return features