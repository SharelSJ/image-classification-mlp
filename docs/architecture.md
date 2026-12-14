# Software Architecture

## Design Principles

- Separate data preparation, model architecture, optimization and evaluation.
- Keep training infrastructure independent of model architecture.
- Separate experiment execution from analysis and visualization.
- Separate numerical computation from artifact persistence.
- Preserve reproducibility across experimental configurations.

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/dataset.py` | Data loading, preprocessing, group-based splitting and batching |
| `src/model.py` | Network architecture and forward computation |
| `src/train.py` | Parameter optimization and multi-epoch training |
| `src/evaluate.py` | Inference and dataset-level metrics |
| `run_experiment.py` | Experiment configuration, orchestration and serialization |
| `tests/` | Computational correctness and component integration |
| `notebooks/` | Model selection, error analysis and representation analysis |
| `results/` | Experimental configurations, metrics and figures |
| `checkpoints/` | Learned model parameters |

## System Architecture

```mermaid
flowchart TD
    R[run_experiment.py]
    D[dataset.py]
    M[model.py]
    T[train.py]
    E[evaluate.py]
    P[save_results]
    S[results/]
    C[checkpoints/]
    N[notebooks/]

    R --> D
    R --> M
    R --> T
    D --> T
    M --> T
    T --> E
    T --> P
    P --> S
    P --> C
    S --> N
    C --> N
    D --> N
    M --> N
    E --> N
```

## Component Interfaces

| Component | Input | Output |
|---|---|---|
| `load_dataset()` | Image directory, resolution | Image vectors, labels, paths |
| `load_groups()` | Metadata, image paths | Group identifiers |
| `group_split()` | Labels, group identifiers, seed | Train, validation and test indices |
| `create_dataloaders()` | Dataset, split indices | DataLoaders |
| `MLP.forward()` | Input batch `(B, D)` | Logits `(B, C)` |
| `train_one_epoch()` | Model, DataLoader, criterion, optimizer, device | Mean training loss |
| `train()` | Model, training and validation loaders, optimization configuration | Training history |
| `evaluate()` | Model, DataLoader, criterion, device | Loss, accuracy, balanced accuracy |
| `run_experiment()` | Experiment configuration, dataset, split indices, device | Trained model, history |
| `save_results()` | Configuration, model, history, epochs | JSON files, model checkpoint |

Training modifies the supplied model parameters in place.
Evaluation computes metrics without updating parameters.

## Execution Architecture

The system separates four architectural layers:

| Layer | Component | Responsibility |
|---|---|---|
| Interface | Python script, notebooks | Initiate experiments and analysis |
| Orchestration | `run_experiment.py` | Configure and coordinate execution |
| Computation | `src/` | Data preparation, model execution, optimization and evaluation |
| Persistence | `results/`, `checkpoints/` | Preserve experimental artifacts |

The orchestration layer coordinates computational modules
without implementing their internal logic.

### Execution Hierarchy

```mermaid
flowchart TD
    A["main()"]
    B["run_experiment()"]
    C["train()"]
    D["train_one_epoch()"]
    E["evaluate()"]
    F["model.forward()"]
    G["loss.backward()"]
    H["optimizer.step()"]
    I["save_results()"]

    A --> B
    A --> I
    B --> C
    C --> D
    C --> E
    D --> F
    F --> G
    G --> H
```

| Abstraction | Unit of Execution |
|---|---|
| `main()` | Research investigation |
| `run_experiment()` | Independent experiment |
| `train()` | Multi-epoch optimization |
| `train_one_epoch()` | Complete dataset pass |
| `optimizer.step()` | Parameter update |
| `model.forward()` | Forward computation |

### Experiment Lifecycle

1. Load and partition the dataset.
2. Select the compute device.
3. Define experimental configurations.
4. Reset random seeds and construct fresh DataLoaders.
5. Initialize independent model parameters and optimizer state.
6. Train and evaluate across epochs.
7. Serialize the configuration, training history and model state.
8. Analyze experimental results.
9. Select a model using validation metrics.
10. Evaluate the selected model on held-out test data.

Each experimental configuration is trained independently.

## Artifact Persistence

Experimental configurations and histories are serialized
as JSON. Model parameters are serialized using PyTorch
state dictionaries.

```text
results/
├── baseline_64/
│   ├── config.json
│   └── history.json
├── capacity_16/
├── capacity_256/
├── decay_weak/
├── decay_strong/
├── capacity_256_early/
│   ├── config.json
│   ├── history.json
│   └── test_metrics.json
└── figures/

checkpoints/
├── baseline_64.pt
├── capacity_16.pt
├── capacity_256.pt
├── decay_weak.pt
├── decay_strong.pt
└── capacity_256_early.pt
```

Checkpoints contain learned parameters and persistent buffers,
rather than the complete model architecture or optimizer state.

The architecture is reconstructed from `src/model.py`
and the saved experiment configuration.

Private datasets, metadata and model checkpoints are
excluded from version control.

## Architectural Constraints

- Preserve project-based dataset partitions.
- Keep test data independent of model selection.
- Keep computational modules independent of notebook state.
- Support alternative model architectures with compatible interfaces.
- Initialize fresh models and optimizers for independent experiments.
- Record experimental configurations and random seeds.
- Preserve experimental evidence independently of runtime memory.

## Verification Strategy

### Automated Verification

| Component | Verification |
|---|---|
| Model | Output shape, parameter count, gradient propagation |
| Single-epoch training | Finite loss, parameter updates, loss reduction |
| Multi-epoch training | History length, finite metrics |
| Metrics | Accuracy and balanced accuracy against known values |
| Evaluation | Finite loss, valid metrics, parameter preservation |

Automated tests use synthetic observations to remain
independent of the private dataset.

### Integration Verification

| Component | Verification |
|---|---|
| Device execution | Training and evaluation on Apple Silicon MPS |
| Dataset integration | Execution using the architectural image dataset |
| Experiment runner | Independent execution of five configurations |
| Persistence | Configuration, history and checkpoint generation |
| Model restoration | Checkpoint loading for inference |
| Reproducibility | Reconstruction of selected model performance |

Run automated tests:

```bash
python -m pytest tests/ -v
```

## Device Management

Device management determines where numerical computation
executes independently of the model architecture.

The pipeline separates host-based data preparation and
reporting from computation on the selected device.

```mermaid
flowchart TD
    subgraph Host
        A[Read images] --> B[Preprocess]
        B --> C[DataLoader]
    end

    subgraph Compute Device
        D[Forward pass] --> E[Loss computation]
        E --> F[Backpropagation]
        F --> G[Parameter updates]
        D --> H[Predictions and metrics]
    end

    C -->|to device| D
    E -->|item| I[Host reporting]
    H -->|item| I
```

### Device Selection

The compute device is selected in `run_experiment.py`.

| Backend | Hardware |
|---|---|
| CUDA | NVIDIA GPU |
| MPS | Apple Silicon GPU |
| CPU | General-purpose processor |

The model is transferred to the selected device before
optimizer construction.

Input batches and labels are transferred during training
and evaluation.

CPU and MPS execution have been verified.
CUDA execution is supported by the device selection logic
but has not been experimentally verified.

### Device Operations

| Operation | Responsibility |
|---|---|
| `.to(device)` | Place tensors or model state on the selected device |
| `.cpu()` | Place tensors on CPU |
| `.numpy()` | Expose compatible CPU tensors as NumPy arrays |
| `.item()` | Extract a scalar value into Python |

Training and evaluation use PyTorch-native operations.
NumPy conversions are reserved for preprocessing,
offline analysis and visualization.

### Design Constraints

- Keep training and evaluation device-independent.
- Keep model parameters and inputs on the same device.
- Minimize unnecessary device transfers and synchronization.
- Verify correctness on CPU and validate GPU execution.
- Profile before optimizing computational performance.

The current implementation extracts batch losses using
`.item()`, which introduces host-device synchronization
during GPU execution.

## Computational Memory

Tensor storage is determined by shape and numerical precision.

```text
Storage = Number of elements × Bytes per element
```

| Data Type | Bits | Bytes per Element |
|---|---:|---:|
| FP64 | 64 | 8 |
| FP32 | 32 | 4 |
| FP16 / BF16 | 16 | 2 |
| INT8 | 8 | 1 |

### Tensor Properties

| Property | Meaning |
|---|---|
| `.shape` | Tensor dimensions |
| `.dtype` | Numerical representation |
| `.device` | Compute device |
| `.numel()` | Number of elements |
| `.element_size()` | Bytes per element |

### Model Parameter Storage

For the current MLP:

```text
Parameters = (12288 × H + H) + (H × 3 + 3)
           = 12292 × H + 3
```

| Model | Parameters | FP32 Parameter Storage |
|---|---:|---:|
| MLP-16 | 196,675 | 0.75 MiB |
| MLP-64 | 786,691 | 3.00 MiB |
| MLP-256 | 3,146,755 | 12.00 MiB |

### Training Memory

For standard FP32 AdamW training:

| Component | Bytes per Parameter |
|---|---:|
| Parameters | 4 |
| Gradients | 4 |
| First optimizer moment | 4 |
| Second optimizer moment | 4 |
| **Subtotal** | **16** |

```text
Estimated training memory =
    Parameter count × 16 bytes
    + Activations
    + Temporary buffers
    + Runtime overhead
```

These are theoretical storage estimates, not measured
peak memory consumption.

Checkpoint size is not equivalent to training memory.

## Current Limitations

- Experiment configurations are defined in Python rather than
  through a configurable command-line interface.
- Repeated experiments using the same name overwrite existing artifacts.
- Checkpoints preserve model state but not complete optimizer state.
- Intermediate checkpoints are not automatically retained.
- GPU performance and peak memory consumption have not been benchmarked.
