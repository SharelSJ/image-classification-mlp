"""
Model evaluation.

Purpose:
    Measure classification performance without parameter updates.

Input:
    Model, DataLoader (batches), criterion, compute device; (TensorDataset is the lookup table)

Output:
    Dataset-level loss, accuracy, and balanced accuracy.

Procedure:
    1. Configure evaluation mode.
    2. Execute gradient-free forward passes.
    3. Accumulate losses, predictions and labels.
    4. Aggregate across batches.
    5. Compute dataset-level metrics.
"""
import torch

# function expects PyTorch tensor -> returns float
def accuracy(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Return the proportion of correct predictions."""
    
    # tensor dtype: boolean True False 
    # -> float 1.0, 0.0 
    # -> extracts scalar from PyTorch tensor(0.7500) to Python float 0.75
    return (y_true == y_pred).float().mean().item()

# gives every class equal importance (1/N of the final score) regardless of frequency
def balanced_accuracy(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Return the mean recall across observed classes."""
    # return ground-truth unique classes: tensor([0, 1, 2])
    classes = torch.unique(y_true)
    # collect recall scores: out of the true_count
    # how many did the model predict correctly
    recalls = []

    # in tensor([0,1,2])
    for cls in classes:
        # partitioning: which positions in y_true belong to a class
        # mask: boolean stencil marks True only at incides belonging to class
        mask = y_true == cls
        # where y_pred predicted class 0, is it true to y_true
        # boolean tensor -> float tensor -> Python float
        recall = (y_pred[mask] == y_true[mask]).float().mean()
        recalls.append(recall)

    return torch.stack(recalls).mean().item()

def evaluate(
    model,
    dataloader,
    criterion,
    device="cpu"
):
    # Setup: 
    model.eval() # Dropout/BatchNorm -> test mode
    # Accumulators
    running_loss = 0.0
    total_samples = 0
    all_preds = []
    all_labels = []
    
    # Disable gradient recording (don't build computational graph)
    # cuts memory usage by ~half; speeds up forward pass
    with torch.inference_mode():

        # Loop over data batches
        for X_batch, y_batch in dataloader:
            # Transforer observations to compute device
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            # Forward pass, compute loss
            scores = model(X_batch)             # Forward pass: scores(B,C)
            loss = criterion(scores, y_batch)   # Compute loss (mean loss per image) for this batch

            # Track sample-weighted loss across entire dataset
            running_loss += loss.item() * X_batch.size(0) # sum of losses in this batch
            total_samples += X_batch.size(0) # count observations that contributed to loss
            
            # Convert logits to predicted class indices
            # (B,C) -> (B,)
            y_pred = scores.argmax(dim=1)
            
            # Collect predictions and ground-truth labels
            all_preds.append(y_pred)
            all_labels.append(y_batch)
            
    # Aggregate observations across batches
    y_pred = torch.cat(all_preds)
    y_true = torch.cat(all_labels)
        
    # Compute dataset-level metrics
    return {
        "loss": running_loss / total_samples,
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred)
    }
