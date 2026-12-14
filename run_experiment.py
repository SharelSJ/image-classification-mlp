"""
Research question:
    Does learning nonlinear representations improve architectural
    image classification under limited-data conditions?

Experiments:
    1. Nonlinear representation learning
       Compare MLP against kNN and linear classification.

    2. Model capacity
       Vary hidden-layer width and trainable parameter count.
       Investigate the relationship between capacity,
       memorization and generalization.

    3. Regularization
       Vary weight decay.
       Investigate whether constraining parameter magnitudes
       improves generalization.

Controlled variables:
    Dataset, group-based split, input resolution, random seed,
    optimizer, learning rate, batch size and number of epochs.

Evaluation:
    Training loss, validation loss, accuracy,
    balanced accuracy and hidden-layer representations.
"""

# Avoiding wildcard imports (import *)
# Explicit imports make orchestrator dependencies visible
import json
from pathlib import Path

import torch
from torch import nn

from src.model import MLP
from src.dataset import load_dataset, load_groups, group_split, create_dataloaders
from src.train import train
from src.evaluate import evaluate

# Shared experiment configurations

# Controlled variables
SEED = 88
IMAGE_SIZE = 64
INPUT_DIM = IMAGE_SIZE * IMAGE_SIZE * 3
NUM_CLASSES = 3

BATCH_SIZE = 5
EPOCHS = 200
LEARNING_RATE = 1e-3

# Independent variables (instead of manually instantiating five models)
# declarative config
EXPERIMENTS = [
    # Baseline
    {"name": "baseline_64", "hidden_dim": 64, "weight_decay": 0.0},
    # Capacity investigation
    {"name": "capacity_16", "hidden_dim": 16, "weight_decay": 0.0},
    {"name": "capacity_256", "hidden_dim": 256, "weight_decay": 0.0},
    # Regularization investigation
    {"name": "decay_weak", "hidden_dim": 64, "weight_decay": 1e-4},
    {"name": "decay_strong", "hidden_dim": 64, "weight_decay": 1e-2},
]


def run_experiment(
    config,
    X,
    y,
    train_idx,
    val_idx,
    test_idx,
    device,
    seed=SEED,
    epochs=EPOCHS
):
    """Execute one independent experimental configuration."""

    print(f"Running: {config['name']}")
    
    # 1. Reset random seed: control stochastic varaition
    torch.manual_seed(seed)

    # 2. Construct DataLoaders: reset batch sampling sequence (DataLoaders shuffle)
    train_loader, val_loader, test_loader = create_dataloaders(
        X, y, 
        train_idx, val_idx, test_idx, 
        batch_size=BATCH_SIZE,
        seed=seed
    )

    # 3. Instantiate fresh model params
    model = MLP(
        input_dim=INPUT_DIM, 
        hidden_dim=config["hidden_dim"], 
        num_classes=NUM_CLASSES
    ).to(device)

    # 4. Instantiate criterion: define optimization objective
    criterion = nn.CrossEntropyLoss()

    # 5. Instantiate optimizer: create independnet optimization state
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=config["weight_decay"]
    )

    # 6. Execute optimization and validation
    history = train(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        epochs=epochs,
        device=device,
    )
    # need the trained model later to save its parameters and 
    # extract learned representations
    return model, history

    
def save_results(config, model, history, epochs):
    """Persist experimental configuration, metrics and model state."""

    # 1. Create output directories: unique directory using the experiment name
    output_dir = Path("results") / config["name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Save complete experiment configuration incl: controlled + indp variables
    full_config = {
        # unpacks existing dictionary into a new dictionary
        **config,
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "batch_size": BATCH_SIZE,
        "epochs": epochs,
        "learning_rate": LEARNING_RATE,
        "optimizer": "AdamW",
        "device": str(next(model.parameters()).device),
        "dtype": str(next(model.parameters()).dtype)
    }

    # 3. Save config + training history: write to disk
    # open file, w write mode, as f reference file
    with open(output_dir / "config.json", "w") as f:
        # serialize python object into file, human-readable formatting
        json.dump(full_config, f, indent=4)
        
    with open(output_dir / "history.json", "w") as f:
        # serialize python object into file, human-readable formatting
        json.dump(history, f, indent=4)
        
    
    # 4. Save model checkpoint (ie, learned parameters)
    torch.save(
        model.state_dict(),
        checkpoint_dir / f"{config['name']}.pt"
    )
    
def main():
    """Coordinate the entire research investigation"""
    # 1. Configure device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Compute device: {device}")


    # 2. Load dataset
    X, y, paths = load_dataset("data/raw", image_size=IMAGE_SIZE)
    groups = load_groups("data/metadata.csv", paths)
    
    # 3. Partition dataset by group split
    train_idx, val_idx, test_idx = group_split(y, groups, seed=SEED)
    
    # 4. Execute experiments
    all_results = {}

    # Debug: limit to baseline
    # for config in EXPERIMENTS[:1]:
    for config in EXPERIMENTS:
    
        # Debug: Temporary integration check
        # epochs = 3
        
        model, history = run_experiment(
            config,
            X,
            y,
            train_idx,
            val_idx,
            test_idx,
            device,
            epochs=EPOCHS
        )
        
        save_results(
            config,
            model,
            history, 
            epochs=EPOCHS
        )

        all_results[config["name"]] = history
        # print(history)
        print(f"Final train loss: {history['train_loss'][-1]:.4f}")
        print(f"Final val loss: {history['val_loss'][-1]:.4f}")
        print(f"Final val accuracy: {history['val_accuracy'][-1]:.2%}")
        print(f"Final balanced accuracy: {history['val_balanced_accuracy'][-1]:.2%}")
        
    return all_results

# To import experiment runner into notebook without
# automatically training five models
if __name__ == "__main__":
    main()