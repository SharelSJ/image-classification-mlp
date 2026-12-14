# Architectural Scene Classification Using a Multilayer Perceptron (MLP)

*Pixels to Worlds · 03*

## How can a neural network learn intermediate representations from pixel observations?

In [Project 01: kNN](https://github.com/SharelSJ/image-classification-knn), classification was based on pairwise distances between pixel representations, without learning model parameters.

In [Project 02: Linear Classification](https://github.com/SharelSJ/image-classification-linear), the classifier introduced parameter learning, mapping pixel intensities directly to class scores through learned weights and biases.

Both approaches operate directly on pixel intensities using a fixed input representation. The linear classifier just learns how much each pixel contributes to a class score. But its additive scoring function cannot capture nonlinear relationships between input features, limiting its representational capacity.

Project 03 introduces hidden layers and nonlinear activation functions to overcome this limitation,through a multilayer perceptron. (MLP). Instead of learning only a classification function over a fixed representation, the network jointly learns intermediate feature representations from the pixel intensities and the classification function.


- **Representation:** From raw pixels to learned intermediate features.
- **Computation:** From affine transformations to nonlinear function composition.
- **Learning:** From analytical gradients in NumPy to automatic differentiation in PyTorch.

## Task

Classify 60 architectural renderings into three categories: interior, exterior and aerial.

Investigate how nonlinear feature learning, model capacity and regularization affect classification and generalization under limited-data conditions.

## Dataset

The dataset and project-based partitioning are reused from the preceding investigations.

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Interior | 3 | 8 | 3 | 14 |
| Exterior | 11 | 12 | 9 | 32 |
| Aerial | 5 | 1 | 8 | 14 |
| **Total** | **19** | **21** | **20** | **60** |

![Dataset](https://raw.githubusercontent.com/SharelSJ/image-classification-knn/main/results/figures/01_dataset.webp)

Images are resized to 64 × 64 RGB, normalized and flattened into 12,288-dimensional vectors.

## Method

### Network Architecture

The baseline MLP consists of one hidden layer with 64 neurons, a ReLU activation function and an output layer with three class scores.

$$Z = XW_1 + b_1$$

$$H = \mathrm{ReLU}(Z)$$

$$S = HW_2 + b_2$$

| Tensor | Meaning | Shape |
|---|---|---|
| X | Input representation | (N, 12288) |
| W1 | Input-to-hidden weights | (12288, 64) |
| Z | Pre-activation values | (N, 64) |
| H | Learned representation | (N, 64) |
| W2 | Hidden-to-output weights | (64, 3) |
| S | Class scores | (N, 3) |

PyTorch's `nn.Linear` stores weight matrices using the `(out_features, in_features)` convention.

Without nonlinear activation functions, successive affine transformations reduce to a single affine transformation. ReLU enables the network to learn nonlinear intermediate representations and decision boundaries.

### Optimization

The network is implemented using PyTorch `nn.Module`, cross-entropy loss, automatic differentiation and AdamW optimization.

| Configuration | Value |
|---|---|
| Activation | ReLU |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 5 |
| Initial training duration | 200 epochs |
| Random seed | 88 |
| Compute backend | MPS |
| Parameter precision | FP32 |

Training and evaluation use device-independent PyTorch operations. Execution was verified on CPU and Apple Silicon GPU.

## Experiments

### 1. Model Capacity

Hidden-layer widths of 16, 64 and 256 are selected on a geometric scale to investigate the relationship between representational dimensionality, parameter count and generalization.

| Model | Parameters | Train Loss | Val Loss | Val Balanced Accuracy |
|---|---:|---:|---:|---:|
| MLP-16 | 196,675 | 0.0015 | 2.3229 | 52.78% |
| MLP-64 | 786,691 | 0.0012 | 2.1675 | 52.78% |
| MLP-256 | 3,146,755 | 0.0005 | 2.8155 | 52.78% |

Results at epoch 200.

Increasing model capacity reduces training loss but does not improve final validation classification performance.

### 2. Regularization

Weight decay is varied while holding the MLP-64 architecture and other experimental conditions constant.

| Weight Decay | Train Loss | Val Loss | Val Balanced Accuracy |
|---|---:|---:|---:|
| 0 | 0.0012 | 2.1675 | 52.78% |
| 0.0001 | 0.0012 | 2.1661 | 52.78% |
| 0.01 | 0.0013 | 2.1539 | 52.78% |

The tested coefficients produce marginal reductions in validation loss without improving final classification accuracy.

### 3. Training Dynamics and Model Selection

![Training dynamics](results/figures/training_dynamics.webp)

Training loss approaches zero while validation loss increases, indicating overfitting.

| Configuration | Best Epoch | Best Val Balanced Accuracy |
|---|---:|---:|
| MLP-16 | 7 | 58.33% |
| MLP-64 | 10 | 58.33% |
| MLP-256 | 11 | 63.89% |
| MLP-64 + weak decay | 10 | 58.33% |
| MLP-64 + stronger decay | 10 | 58.33% |

MLP-256 at epoch 11 is selected using validation balanced accuracy. Retraining the selected configuration reproduces the validation result of 63.89%.

## Representation Analysis

### Hidden-Layer Activations

![From pixels to learned representations](results/figures/representation_pipeline.webp)

Each input image is transformed from 12,288 pixel
features into 256 nonlinear hidden activations before
classification.

The activation patterns exhibit sparsity and substantial
similarity across scene categories, with differences
in activation magnitude between observations.

Although the network learns intermediate representations,
these representations do not produce reliable semantic
classification on held-out architectural projects.

The 16 × 16 activation grid is an arbitrary arrangement
of hidden neurons, not a spatial feature map.

### Principal component analysis (PCA)
Principal component analysis (PCA) is applied independently to raw pixel vectors and hidden-layer activations extracted from the selected MLP.

The analysis uses the same 40 training and validation observations.

![Raw pixels vs. learned features](results/figures/representation_pca.webp)

| Representation | Dimensions | Variance Captured by PC1 and PC2 |
|---|---:|---:|
| Raw pixels | 12,288 | 37.56% |
| Learned features | 256 | 83.25% |

The learned representation concentrates variance along fewer principal directions. Partial class organization emerges, although substantial overlap remains.

Increased variance concentration does not necessarily imply semantic separation or improved generalization. This analysis is exploratory and includes training observations.

## Results

The selected MLP-256 is evaluated on 20 held-out images.

| Metric | Result |
|---|---:|
| Test loss | 1.7821 |
| Test accuracy | 45.00% |
| Balanced test accuracy | 33.33% |

![Test confusion matrix](results/figures/confusion_matrix.webp)

The model predicts every test observation as exterior, matching the majority-class baseline.

### Cross-Project Comparison

| Model | Input Resolution | Test Accuracy | Balanced Test Accuracy |
|---|---|---:|---:|
| kNN | 16 × 16 | 65.00% | 71.30% |
| Linear classifier | 64 × 64 | 55.00% | 48.61% |
| MLP-256 | 64 × 64 | 45.00% | 33.33% |

Results are drawn from the group-aware evaluations in Projects 01, 02 and 03.

The comparison is exploratory. Input resolution, optimization, model selection and training protocols differ across projects. The linear classifier was refitted using the combined training and validation sets.

## Findings

- Increasing model capacity improves training-set fitting but does not necessarily improve generalization.
- Earlier checkpoint selection improves validation performance relative to prolonged optimization.
- The tested weight decay coefficients have limited observable effects.
- Nonlinear feature learning transforms the geometry of the input representation without establishing reliable semantic generalization.

The dataset size, class imbalance, project-based distribution differences and lack of explicit spatial inductive bias are potential contributing factors.

These experiments use one random seed and one dataset partition.

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Verify the implementation:

```bash
python -m pytest tests/ -v
```

Run the controlled experiments:

```bash
python run_experiment.py
```

Experiment configurations and training histories are stored in `results/`. Model checkpoints are stored locally in `checkpoints/`.

Analysis and visualization are conducted in `notebooks/`.

The original architectural dataset and metadata remain private.

## Next Investigation

Project 04 investigates convolutional neural networks, introducing spatial locality and parameter sharing into visual representation learning.

Rather than simply increasing model capacity, the next investigation examines whether changing the architecture's inductive bias improves generalization.

## Pixels to Worlds

An independent research engineering program investigating how machines learn representations of the physical world.