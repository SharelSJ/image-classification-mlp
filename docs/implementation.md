# Implementation Record

## 1. Data Pipeline

- [x] Reuse preprocessing and project-based splits
- [x] Convert image arrays into PyTorch tensors
- [x] Construct TensorDataset and DataLoaders
- [x] Verify tensor dimensions and dataset integration

## 2. Model Architecture

- [x] Implement MLP using nn.Module
- [x] Implement nonlinear activation using ReLU
- [x] Verify forward computation
- [x] Verify parameter count
- [x] Verify gradient propagation

## 3. Training

- [x] Configure cross-entropy objective
- [x] Implement single-epoch optimization
- [x] Implement multi-epoch training
- [x] Verify parameter updates and loss reduction
- [x] Record training and validation history
- [x] Verify CPU and MPS execution

## 4. Evaluation

- [x] Implement PyTorch-native classification metrics
- [x] Implement gradient-free inference
- [x] Verify metric correctness and parameter preservation
- [x] Evaluate held-out observations

## 5. Experiment Orchestration

- [x] Define independent experiment configurations
- [x] Control random seeds and dataset partitions
- [x] Initialize independent models and optimizers
- [x] Implement reusable experiment runner
- [x] Serialize configurations and training histories
- [x] Save and restore model checkpoints

## 6. Experimental Investigation

- [x] Nonlinear representation learning
- [x] Model capacity: hidden widths of 16, 64 and 256
- [x] Regularization: AdamW weight decay
- [x] Training dynamics and overfitting
- [x] Validation-based model selection
- [x] Selected checkpoint reconstruction
- [x] Final held-out test evaluation
- [x] Classification error analysis
- [x] Learned representation analysis using PCA

## 7. Acceptance Criteria

- [x] Model architecture is independent of training logic
- [x] Training runs independently of notebooks
- [x] Experiments accept configurable hyperparameters
- [x] Dataset partitioning and random seeds are controlled
- [x] Tensor shapes and parameter counts are tested
- [x] Experiment configurations and histories are saved
- [x] Model checkpoints can be restored for inference
- [x] Research claims are supported by experimental evidence
- [x] Final test metrics are serialized
- [x] Research figures and README are finalized

## Out of Scope

- Alternative activation functions
- Weight initialization comparisons
- Learning rate search
- Optimizer comparisons
- Deeper network architectures
- Class-weighted loss
- GPU performance benchmarking

These investigations are intentionally deferred to
avoid expanding the scope beyond the research question.