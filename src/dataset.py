# Prepare observations

# Data pipeline from raw architectural images to numerical observations
# X,y (prepares features and labels)


import torch
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
from pathlib import Path          # Navigate files and directories
from PIL import Image             # Decode and process images
import numpy as np                # Numerical operations

# X(N,D), y(N,), image_paths_all
def load_dataset(data_dir, image_size=64, color_mode="RGB"):

    # Define class-to-label mapping
    class_to_label = {
        "interior": 0,
        "exterior": 1,
        "aerial": 2
    }

    # From data_dir dataset, load image file paths to image_paths_all
    image_paths_all = sorted([
        path for path in Path(data_dir).rglob("*")
        if path.is_file()
        and path.suffix.lower() in {
            ".webp",
            ".png",
            ".jpg"
        }
    ])
    
    X_list = []
    y_list = []
    
    # Associate each image path with label
    for path in image_paths_all:
        class_name = path.parent.name
        label = class_to_label[class_name] # y
        
        # X
        vec = preprocess_image(
            path,
            image_size=image_size,
            color_mode=color_mode)
        
        X_list.append(vec)
        y_list.append(label)

    X = np.array(X_list)
    y = np.array(y_list)
    
    return X, y, image_paths_all

# PIL Image object -> (D,)
def preprocess_image(image_path, image_size=64, color_mode="RGB"):

    
    # Context manager to close image file after reading
    with Image.open(image_path) as image:
        image = image.convert(color_mode)
        image = image.resize((image_size, image_size))

        image_array = np.array(image).astype(np.float32) / 255.0
        image_vector = image_array.flatten()

    return image_vector

# get y indices for data split
def group_split(y, groups, seed=88, n_trials=5000):

    y = np.asarray(y)
    groups = np.asarray(groups)

    assert len(y) == len(groups)

    rng = np.random.default_rng(seed)

    unique_groups = np.unique(groups)
    classes = np.unique(y)

    n_groups = len(unique_groups)

    if n_groups < 3:
        raise ValueError("At least three independent groups are required.")

    # Target proportions
    target = np.array([0.6, 0.2, 0.2])

    best_score = np.inf
    best_split = None

    for _ in range(n_trials):

        # 1. Shuffle groups
        shuffled = rng.permutation(unique_groups)

        # 2. Allocate entire groups
        n_val = max(1, round(n_groups * 0.2))
        n_test = max(1, round(n_groups * 0.2))
        n_train = n_groups - n_val - n_test

        train_groups = shuffled[:n_train]
        val_groups = shuffled[n_train:n_train + n_val]
        test_groups = shuffled[n_train + n_val:]

        # 3. Retrieve observation indices
        train_indices = np.where(np.isin(groups, train_groups))[0]
        val_indices = np.where(np.isin(groups, val_groups))[0]
        test_indices = np.where(np.isin(groups, test_groups))[0]

        splits = [train_indices, val_indices, test_indices]

        # 4. Require every class in every split
        if any(len(np.unique(y[idx])) != len(classes)
               for idx in splits):
            continue

        # 5. Measure deviation from target split sizes
        proportions = np.array([
            len(idx) / len(y) for idx in splits
        ])

        size_error = np.sum((proportions - target) ** 2)

        # 6. Measure deviation from target class allocation
        class_error = 0

        for cls in classes:

            total_cls = np.sum(y == cls)

            class_proportions = np.array([
                np.sum(y[idx] == cls) / total_cls
                for idx in splits
            ])

            class_error += np.sum(
                (class_proportions - target) ** 2
            )

        score = size_error + class_error / len(classes)

        # 7. Retain best partition
        if score < best_score:
            best_score = score
            best_split = splits

    if best_split is None:
        raise ValueError(
            "No valid group split found containing all classes."
        )

    train_indices, val_indices, test_indices = best_split

    # 8. Verify no group overlap
    assert not set(groups[train_indices]) & set(groups[val_indices])
    assert not set(groups[train_indices]) & set(groups[test_indices])
    assert not set(groups[val_indices]) & set(groups[test_indices])

    # 9. Verify complete dataset coverage
    combined = np.concatenate(best_split)

    assert len(combined) == len(y)
    assert len(np.unique(combined)) == len(y)

    return train_indices, val_indices, test_indices

def create_dataloaders(
    X,
    y,
    train_indices,
    val_indices,
    test_indices,
    batch_size=5,
    seed=88
):
    # Convert NumPy arrays into tensors
    # Instantiate TensorDataset objects
    # Instantiate DataLoader objects
    # Return train, validation and test loaders
    
    # Convert NumPy arrays to PyTorch tensors: X and y from load_dataset()
    X_tensor = torch.from_numpy(X).float() # torch.float32 Features (60, 12288) (N,D)
    y_tensor = torch.from_numpy(y).long() # torch.int64 Labels (60,) (N,)

    # The lookup containers
    # Construct datasets for each split: train, val, test
    # dataset = TensorDataset(X_tensor, y_tensor) # (x0, y0) (x1, y1)... (feature vector, corresponding label)
    train_dataset = TensorDataset(
        X_tensor[train_indices],
        y_tensor[train_indices]
    )

    val_dataset = TensorDataset(
        X_tensor[val_indices],
        y_tensor[val_indices]
    )

    test_dataset = TensorDataset(
        X_tensor[test_indices],
        y_tensor[test_indices]
    )
    
    # Seed training shuffle
    generator = torch.Generator().manual_seed(seed)

    # Stacks (D,) into (N,D) batches
    # Construct DataLoaders: train, val, test
    # controls how observations are presented to the model
    # Training observations shuffled; Val/Test retain order
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        # fresh random order every time a new epoch starts
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader

# metadata.csv + image paths
def load_groups(metadata_path, image_paths):
    # Load metadata indexed by filename
    metadata = pd.read_csv(metadata_path)
    metadata = metadata.set_index("filename")

    # Align metadata with loaded image order
    filenames = [path.name for path in image_paths]
    groups = metadata.loc[filenames, "group_id"].to_numpy()

    return groups