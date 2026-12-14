# Define model

import torch
from torch import nn

class MLP(nn.Module):
    
    def __init__(
        self,
        input_dim: int = 12288,
        hidden_dim: int = 64,
        num_classes: int = 3
    ):
        # initialize parent nn.Module; track model params
        super().__init__()
        # Define (store/register) network layers
        # Execute layeres in sequence
        self.net = nn.Sequential(
            # nn.Linear creates and initializes weights and biases using Kaiming initialization
            # nn.Module registers the trainable parameters.
            # W1 = net.0.weight, b1 = net.0.bias
            nn.Linear(input_dim, hidden_dim),
            # nn.Relu = net.1 (no params)
            nn.ReLU(),
            # W2 = net.2.weight, b2 = net.2.bias
            nn.Linear(hidden_dim, num_classes)
        )
    
    # Define how input tensors become output tensors
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)