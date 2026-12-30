import torch.nn as nn

class MLPModel(nn.Module):
    # First we will have our constructor
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 128)
        self.layer2 = nn.Linear(128, 64)
        self.layer3 = nn.Linear(64, 32)
        self.layer4 = nn.Linear(32, 10)
        self.flatten = nn.Flatten()
        # Deep SHAP attaches a separate hook to each activation.
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()
    
    def forward(self, x):
        x = self.flatten(x) # We need to do this since MLP expects only 1D Alternatives can be x = x.view(x.size(0), -1) or reshape, and  note that we did not flatten the batch size
        x = self.layer1(x)
        x = self.relu1(x)
        x = self.layer2(x)
        x = self.relu2(x)
        x = self.layer3(x)
        x = self.relu3(x)
        x = self.layer4(x)

        return x

def getMLPModel():
    return MLPModel()
