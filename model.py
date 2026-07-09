import torch 
import torch.nn as nn
import torch.nn.functional as F

class cnn(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3,16,3,1,1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2,2)

        self.conv2 = nn.Conv2d(16,32,3,1,1)
        self.bn2 = nn.BatchNorm2d(32)
        
        #fc layers
        self.fc1 = nn.Linear(115200,64)
        self.out = nn.Linear(64,3)

    def forward(self,x):
        #conv 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        #conv 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        #flatten
        x = torch.flatten(x,1)
        #fc layer
        x = F.relu(self.fc1(x))
        x = self.out(x)

        return x

