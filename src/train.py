# Optimize supplied model

import torch
from torch import nn

# Interface
#   Receives model -> optimizes params
#   Doesn't need to know model architecture

# Model -> Updated model parameters
# Training DataLoader -> Training loss
# Loss function -> Training history
# Optimizer	
# Number of epochs

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device="cpu"
) -> float:
    
    # Set training mode
    # (Configs model behavior; sets internal flag. model.train() True, model.eval() False)
    model.train()
    
    running_loss = 0.0
    total_samples = 0
    
    # Bring in data
    for X_batch, y_batch in dataloader:
        
        # Transforer observations to compute device
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        # Parameter optimization
        optimizer.zero_grad()               # 1. Clear previously stored gradients
        scores = model(X_batch)             # 2. Forward pass: activations + computational graph
        loss = criterion(scores, y_batch)   # 3. Compute loss (returns scalar objective: mean loss per image)
        loss.backward()                     # 4. Backpropagate gradients
        optimizer.step()                    # 5. Update parameters
        
        # Experimental statistics
        # Accumulate loss across all images in epoch
        #   recover total sum of losses of batch
        #   extract scalar loss as plain Python float * number of images in batch (N)
        running_loss += loss.item() * X_batch.size(0) # 6. Accumulate loss and sample count
        # count how many observations contributed to loss
        total_samples += X_batch.size(0)
        
    #  total loss / total samples
    return running_loss / total_samples

# Multi epoch trainign
# def train(
#     model,
#     epoch="200",
#     dataloader,
#     criterion,
#     optimizer,
#     device="cpu"
# ) -> float:
    