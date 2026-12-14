# Assert
# returned loss is finite 
# model params have changed
# repeated optimization can reduce loss on tiny fixed dataset

import math
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from src.model import MLP
from src.evaluate import accuracy, balanced_accuracy, evaluate

def test_metrics():

    y_true = torch.tensor([0, 0, 1, 1, 1, 2])
    y_pred = torch.tensor([0, 1, 1, 1, 1, 0])
    
    # assertions
    assert math.isclose(
        accuracy(y_true, y_pred), 4/6, rel_tol=1e-6
    )

    assert math.isclose(
        balanced_accuracy(y_true, y_pred), 0.5, rel_tol=1e-6
    )

def test_evaluation():

    torch.manual_seed(88)

    X = torch.randn(5, 12288)
    y = torch.tensor([0, 1, 2, 0, 1])

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=5)

    model = MLP()
    criterion = nn.CrossEntropyLoss()

    # Copy parameters before evaluation
    old_params = [
        p.detach().clone()
        for p in model.parameters()
    ]

    # Run evaluation
    metrics = evaluate(model, loader, criterion)

    # 1. Finite loss
    assert math.isfinite(metrics["loss"])

    # 2. Valid accuracy range
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["balanced_accuracy"] <= 1

    # 3. Parameters remain unchanged
    assert all(
        torch.equal(old, new)
        for old, new in zip(old_params, model.parameters())
    )