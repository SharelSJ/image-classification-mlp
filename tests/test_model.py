# Instantiate + verify model

import torch

from src.model import MLP

# Info flows in forward pass? (N,D) -> (N,C)
def test_forward_shape(batch_size: int=5, input_dim: int=12288, num_classes: int=3):
    
    # instantiate
    model = MLP(input_dim=input_dim, num_classes=num_classes)

    #synthetic input
    x = torch.randn(batch_size, input_dim)
    
    # forward pass
    scores = model(x)

    # check
    assert scores.shape == (batch_size, num_classes)
    
# Constructs the right shape?
# Model architecture determins number of params
def test_parameter_count(input_dim: int=12288, hidden_dim: int=64, num_classes: int=3):
    
    model = MLP(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    
    # number of elements
    # loops over each net.0.weight, etc
    count = sum(p.numel() for p in model.parameters())
    
    assert count == (input_dim * hidden_dim + hidden_dim) + (hidden_dim * num_classes + num_classes)
    
# Backward pass: Does model receive learning signals?
def test_gradient_flow(batch_size: int=5, input_dim: int=12288):
    
    model = MLP(input_dim=input_dim)

    x = torch.randn(batch_size, input_dim)
    scores = model(x)
    
    # logits -> backprop starts from scalar objective, hence .sum()
    objective = scores.sum()
    # calculates the gradients of loss and stores them inside each parameter's .grad attribute.
    objective.backward()
    
    # gradients reach all registered params, contain no NaN or inf values
    for p in model.parameters():
        # p.grad received a tensor; gradient is attached to parameter object
        #   model.net[0].weight -> # W1
        #   model.net[0].weight.grad -> # dL/dW1
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    
    
    
    