import torch
import torch.nn as nn
import torch.nn.functional as F



class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1_layer = nn.Conv2d(3, 12, 5) # (12, 28, 28), 3 RGB channels, applying 12 kernels of 5x5
        self.pool = nn.MaxPool2d(2, 2) # 2x2 -> (12, 14, 14), extracts the maximum value from each 2x2 block
        self.conv2_layer = nn.Conv2d(12, 24, 5) #(24, 10, 10) -> max pooling -> (24, 5, 5) -> Flatten (24, 5, 5)
        self.fc1 = nn.Linear(24 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        
    def forward(self, x):
        # Feeding the input data, applying the kernels and ReLU activation function
        x = self.pool(F.relu(self.conv1_layer(x))) 
        x = self.pool(F.relu(self.conv2_layer(x)))
        x = torch.flatten(x, 1)
        # Apply weights and biases 
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x