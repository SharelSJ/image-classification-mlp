# Architectural Scene Classification using a Multilayer Perceptron (MLP)

*Pixels to Worlds · 03* (Neural Networks)

## How can a neural network learn intermediate representations from pixel observations?

In [Project 01: kNN](https://github.com/SharelSJ/image-classification-knn), classification was based on pairwise distances between pixel representations.

In [Project 02: Linear Classification](https://github.com/SharelSJ/image-classification-linear), a linear classifier introduced parameter learning, mapping 12,288 input features directly to three class scores through learned weights and biases.

$$f(X; W, b) = XW + b$$

Both approaches operated directly on pixel intensities. Project 03 introduces hidden layers and nonlinear activation functions, enabling the network to learn intermediate feature representations before classification.

- **Representation:** From raw pixel intensities to learned intermediate features.
- **Computation:** From a single affine transformation to a composition of affine transformations and nonlinear functions.
- **Learning:** From analytical gradients in NumPy to automatic differentiation in PyTorch.

## Task

Classify the same 60 architectural renderings into three categories: interior, exterior and aerial.

Implement a multilayer perceptron in PyTorch and investigate how network architecture and optimization affect classification performance and generalization.

## Dataset

Reuse the dataset, preprocessing pipeline and project-based data split from Projects 01 and 02 for experimental consistency.

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Interior | 3 | 8 | 3 | 14 |
| Exterior | 11 | 12 | 9 | 32 |
| Aerial | 5 | 1 | 8 | 14 |
| **Total** | **19** | **21** | **20** | **60** |

![Dataset](https://raw.githubusercontent.com/SharelSJ/image-classification-knn/main/results/figures/01_dataset.webp)

## Method

### 1. Input representation

Images are resized to 64 × 64, normalized and flattened into 12,288-dimensional vectors.

### 2. Network architecture

The initial architecture consists of one hidden layer with 64 neurons, a ReLU activation function and an output layer with three class scores.

$$Z = XW_1 + b_1$$

$$H = \mathrm{ReLU}(Z)$$

$$S = HW_2 + b_2$$

| Tensor | Meaning | Shape |
|---|---|---|
| `X` | Input features | `(N, 12288)` |
| `W1` | Input-to-hidden weights | `(12288, 64)` |
| `b1` | Hidden-layer biases | `(64,)` |
| `Z` | Pre-activation values | `(N, 64)` |
| `H` | Hidden representation | `(N, 64)` |
| `W2` | Hidden-to-output weights | `(64, 3)` |
| `b2` | Output-layer biases | `(3,)` |
| `S` | Class scores | `(N, 3)` |

The equations use the `(in_features, out_features)` convention. PyTorch's `nn.Linear` stores weights as `(out_features, in_features)`.

| Layer | Weights | Biases | Parameters |
|---|---:|---:|---:|
| Input → Hidden | 786,432 | 64 | 786,496 |
| Hidden → Output | 192 | 3 | 195 |
| **Total** | **786,624** | **67** | **786,691** |

### 3. Nonlinearity

Without nonlinear activation functions, consecutive affine transformations reduce to a single affine transformation.

ReLU introduces nonlinear representational capacity, allowing the network to learn more complex decision boundaries.

### 4. Parameter optimization

The network is implemented using `nn.Module`, with parameters managed by PyTorch.

Cross-entropy loss provides the training objective. Gradients are computed through automatic differentiation and backpropagation, and parameters are updated using gradient-based optimizers.

### 5. Model execution

Training and inference are separated through model modes (`model.train()` and `model.eval()`) and gradient management (`torch.inference_mode()`).

The initial model contains 786,691 trainable parameters, occupying approximately 3.00 MiB at FP32, excluding activations, gradients and optimizer state. Inference supports both individual and batched inputs.

## Training Configurations & Experiments

| Variable | Investigation |
|---|---|
| Hidden-layer width | Representational capacity |
| Activation function | Effect of nonlinearity |
| Weight initialization | Gradient propagation and convergence |
| Learning rate | Optimization stability |
| Optimizer | SGD versus Adam |
| Regularization | Weight decay and dropout |

Classification performance, convergence and generalization are evaluated against the linear classifier baseline.

### Model capacity

Hidden-layer widths of 16, 64 and 256 are selected on a geometric scale to investigate the effect of model capacity under limited-data conditions. Network depth, input resolution, dataset partitioning and optimization settings remain fixed to isolate the effect of hidden-layer width.

## Representation Analysis

Hidden-layer activations and learned feature representations.

To investigate how nonlinear feature learning transforms the input space, principal component analysis (PCA) is applied independently to raw pixel vectors and hidden-layer activations extracted from the selected MLP-256 model.

The analysis uses the same 40 training and validation observations in both representation spaces.

| Representation | Dimensions | Variance Captured by PC1 and PC2 |
| --- | ---: | ---: |
| Raw pixels | 12,288 | 37.56% |
| Learned hidden features | 256 | 83.25% |

The learned representation exhibits a greater concentration of variance along its first two principal components. Partial class organization emerges, particularly among interior and aerial observations, although substantial overlap remains between categories.

These observations demonstrate that the network transforms the geometry of the input representation. However, increased variance concentration and partial class separation do not establish semantic generalization, as evidenced by the model's held-out test performance.

![Raw pixels vs. learned features](results/figures/representation_pca.webp)

> **Note:** The PCA analysis is exploratory and includes observations used during training.

## Results

Despite near-zero training loss in the extended training runs, the selected MLP failed to generalize to held-out architectural projects, predicting all test observations as exterior. Increasing model capacity and applying weight decay did not resolve the observed generalization limitations.

## Pixels to Worlds

An independent study of how machines learn representations of the physical world.