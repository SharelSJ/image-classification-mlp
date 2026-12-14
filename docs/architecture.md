# Software Architecture

## Design Principles

- Separate data preparation, model architecture,
  optimization and evaluation.
- Keep training infrastructure independent of model architecture.
- Separate experimental execution from analysis and visualization.
- Preserve reproducibility across experimental configurations.

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/dataset.py` | Data loading, preprocessing, dataset splits and batching |
| `src/model.py` | Network architecture and forward computation |
| `src/train.py` | Loss computation, backpropagation and parameter updates |
| `src/evaluate.py` | Inference, predictions and evaluation metrics |
| `run_experiment.py` | Experiment configuration and orchestration |
| `tests/` | Computational correctness |
| `notebooks/` | Representation analysis and visualization |
| `results/` | Recorded experimental evidence |

## System Architecture

```mermaid
flowchart TD
    R[run_experiment.py]
    D[dataset.py]
    M[model.py]
    T[train.py]
    E[evaluate.py]
    S[results/]
    N[notebooks/]

    R --> D
    R --> M
    D --> T
    M --> T
    T --> E
    D --> E
    E --> S
    S --> N
```

## Interfaces

| Component | Input | Output |
|---|---|---|
| Dataset | Image and metadata | Input tensor, label |
| Model | Input batch `(B, D)` | Logits `(B, C)` |
| Training | Model, data, optimizer | Trained model, training history |
| Evaluation | Trained model, data | Predictions, metrics |

## Architectural Constraints

- Preserve project-based dataset splits.
- No dependence on notebook execution order.
- Training and evaluation must accept alternative model architectures.
- Record configurations and random seeds.
- Keep private data outside version control.

## Execution Architecture

The application separates four architectural layers:

| Layer | Component | Responsibility |
|---|---|---|
| Interface | CLI | Receive experiment configuration |
| Orchestration | run_experiment.py | Coordinate execution |
| Computation | src/ | Data, model, training and evaluation |
| Persistence | results/, checkpoints/ | Store experimental artifacts |

Notebooks provide an interactive interface for
inspection, analysis and visualization.

The orchestration layer coordinates computational
modules without implementing their internal logic.

## Verification Strategy: establishing correctness

| Component | Verification |
|---|---|
| Dataset | Tensor shapes, label alignment, split integrity |
| Model | Output shape, parameter count, gradient propagation |
| Training | Finite loss, parameter updates, loss reduction |
| Evaluation | Metric correctness, parameter preservation, batch independence |
| Pipeline | End-to-end execution and artifact generation |

Tests use synthetic observations where possible
to remain independent of the private dataset.

## Device Management: where the computation physically executes

The pipeline separates CPU-based data preparation and
reporting from GPU-based numerical computation.

```mermaid
flowchart TD
    subgraph CPU
        A[Read images] --> B[Preprocess]
        B --> C[DataLoader]
    end

    subgraph GPU
        D[Forward pass] --> E[Loss]
        E --> F[Backpropagation]
        F --> G[Parameter updates]
        D --> H[Evaluation metrics]
    end

    C -->|.to device| D
    H -->|.item| I[CPU: Reporting]
```

### Device selection

The compute device is configured in `run_experiment.py`.

| Backend | Hardware |
|---|---|
| CUDA | NVIDIA GPU |
| MPS | Apple Silicon GPU |
| CPU | General-purpose processor |

The model is transferred to the selected device before
optimizer construction. Input batches and labels are
transferred during training and evaluation.

### Device operations

| Operation | Responsibility |
|---|---|
| `.to(device)` | Transfer tensors or model state |
| `.cpu()` | Transfer tensor to CPU |
| `.numpy()` | Expose a compatible CPU tensor as a NumPy array |
| `.item()` | Extract a scalar into Python |

### Design constraints

- Keep training and evaluation device-independent.
- Use PyTorch-native numerical operations.
- Keep model parameters and input tensors on the same device.
- Minimize unnecessary device transfers and synchronization.
- Verify correctness on CPU and validate execution on GPU.
- Profile before optimizing computational performance.

## Computational Memory

Parameter storage = parameter count × bytes per parameter.

FP32 = 4 bytes
FP16 / BF16 = 2 bytes
INT8 = 1 byte

For standard FP32 AdamW training:
- Parameters: 4 bytes/parameter
- Gradients: 4 bytes/parameter
- First moment: 4 bytes/parameter
- Second moment: 4 bytes/parameter

Estimated training memory:
16 bytes/parameter + activations + runtime overhead.

Checkpoint size is not equivalent to training memory.