# Assert
# returned loss is finite 
# model params have changed
# repeated optimization can reduce loss on tiny fixed dataset

import math 
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from src.model import MLP
from src.train import train_one_epoch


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
        weight_decay=1e-4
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