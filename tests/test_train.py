# Assert
# returned loss is finite 
# model params have changed
# repeated optimization can reduce loss on tiny fixed dataset

import math 
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from src.model import MLP
from src.train import train_one_epoch, train


def test_train():
    
    torch.manual_seed(88)
    
    # synthetic mini fixed dataset
    X = torch.randn(5, 12288)
    y = torch.tensor([0, 1, 2, 0, 1])
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=5)

    # instantiate model
    model = MLP()

    # Preserve initial param values - copy params before trianing
    old_params = [
        # disconnect tensor from computational graph
        # create indp copy of values
        p.detach().clone()
        for p in model.parameters()
    ]

    # Config optimization
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), # passes the parameters it's responsible for updating
        lr=1e-3, 
        weight_decay=0.0
    )  

    # Execute repeated optimization
    losses = []
    
    for _ in range(10):
        
        loss = train_one_epoch(
            model,
            loader,
            criterion,
            optimizer,
            device="cpu"
        )

        losses.append(loss)
        
    # 1. loss remains finite
    assert all(math.isfinite(loss) for loss in losses)
    
    # 2. parameters changed
    # zip() pairs each original parameter tensor with its updated counterpart.
    # torch.equal() checks whether their numerical values are identical.
    # any() checks whether at least one parameter tensor has changed.
    assert any(
        not torch.equal(old, new)
        for old, new in zip(old_params, model.parameters())
    )
    
    # 3. optimization reduces loss
    # last (most recent) loss is less than the first loss
    assert losses[-1] < losses[0]
    
def test_multi_epoch():
    
    torch.manual_seed(88)
    
    # 1. Construct small synthetic dataset
    X = torch.randn(5, 12288)
    y = torch.tensor([0, 1, 2, 0, 1])
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=5)
    
    # 2. Instantiate model, criterion, optimizer
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3, 
        weight_decay=0.0
    )
    
    # 3. Call train() for three epochs.
    history = train(
        model,
        train_loader=loader,
        val_loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        epochs=3,
        device="cpu"
    )    
    
    # 4. Assert that each history list contains three measurements.
    # 5. Assert that all recorded metrics are finite.
    for key, values in history.items():
        assert len(values) == 3, f"{key} had {len(values)} instead of 3."
        # assert all(math.isfinite(v) -> is this number finite, not NaN/inf
        # for v in values: every value in values list
        assert all(math.isfinite(v) for v in values), f"{key} has non-finite values: {values}"
    
    
    