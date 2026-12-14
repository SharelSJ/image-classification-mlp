# Optimize supplied model

import torch
from torch import nn
from src.evaluate import evaluate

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
        
    #  mean loss per sample: total loss / total samples
    return running_loss / total_samples

# Multi-epoch orchestrator
# train() delegates tensors, gradients, GPU memory to lower-level functions
def train(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    epochs=200,
    device="cpu"
) -> dict:
    """Coordinate multi-epoch optimization and validation.

    Procedure:
        1. Optimize model parameters for one epoch.
        2. Evaluate performance on validation data.
        3. Record dataset-level metrics.
        4. Repeat for the specified number of epochs.

    Returns:
        History of training loss and validation metrics.

    The supplied model is updated in place.
    """

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_balanced_accuracy": []
    }

    for epoch in range(epochs):

        # 1. Optimize for one epoch: train.py
        train_loss = train_one_epoch(
            model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )
        
        # 2. Evaluate on validation dataset: evaluate.py
        # (check generalization on unseen data, no params update)
        val = evaluate(
            model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )
        
        # 3. Append measurements to history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_accuracy"].append(val["accuracy"])
        history["val_balanced_accuracy"].append(val["balanced_accuracy"])
                

    return history
    
        