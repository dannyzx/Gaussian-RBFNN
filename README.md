# Gaussian Radial Basis Function Neural Networks (GRBFNNs)

PyTorch implementation of [Learning active subspaces and discovering important features with Gaussian radial basis functions neural networks](https://doi.org/10.1016/j.neunet.2024.106335), published in *Neural Networks* (2024).

GRBFNNs learn a shared positive semidefinite precision matrix in the Gaussian kernel. Its spectrum reveals directions of the learned metric and provides a feature-importance measure alongside predictions.

## Model

For center $c_j$, the Gaussian feature is

$$
\phi_j(x)=\exp\left[-\tfrac12(x-c_j)^T P(x-c_j)\right],\qquad P=LL^T.
$$

The implementation learns the lower-triangular entries of $L$. The forward pass evaluates the equivalent squared Euclidean distance in the transformed space $x^TL$, avoiding explicit construction of $P$. The original regularizer on the factor and the original spectral importance formula are retained.

## Installation

```bash
git clone https://github.com/dannyzx/Gaussian-RBFNN.git
cd Gaussian-RBFNN
pip install -e '.[examples,test]'
```

## Quick start

```python
import torch
from grbfnn import GaussianRBFNetworkC

torch.manual_seed(42)
X = torch.randn(128, 3)
y = (X[:, 0] > 0).float()
model = GaussianRBFNetworkC(
    gaussian_regularizer=1e-3,
    centers_regularizer=None,
    weights_regularizer=1e-5,
    learnable_centers=False,
    centers=X[:16],
    initialization="scaled_identity",
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(300):
    optimizer.zero_grad()
    loss = model.training_loss(X, y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    probabilities = model(X)
    importance, eigenvalues, eigenvectors = model.feature_importance()
    active_directions = eigenvectors[:, -2:].flip(1)
```

| Model | Forward output | Targets |
| --- | --- | --- |
| `GaussianRBFNetworkC` | Binary probabilities, shape (N,) | Float labels 0 or 1 |
| `GaussianRBFNetworkMC` | Log probabilities, shape (N, K) | Long integer class indices |
| `GaussianRBFNetworkR` | Scalar predictions, shape (N,) | Float targets |

For multiclass classification pass `n_outputs=K`; use `predict_proba(X)` for probabilities. All models support `training_loss(X, y)` and the legacy `evaluate_loss(y, y_hat)` interface. Inputs and targets must be on the same device as the model; input floating-point dtype must match the model. Fixed centers are now serialized as buffers and follow `model.to(...)`. For old checkpoints with fixed centers, instantiate with the original centers and load with `strict=False` (verify that only the centers key is missing).

The default `initialization="normal"` preserves the original random initialization; `"scaled_identity"` is an optional alternative. Regularizers and centers are user-supplied hyperparameters; fit preprocessing and center selection on training data only.

## Interpretation

`compute_precision()` returns $P$. `feature_importance()` returns normalized scores and eigenpairs in ascending eigenvalue order; select the last columns for dominant directions. In the zero-matrix case all importance scores are zero. The original absolute-eigenvector spectral score remains the default. It can depend on the eigenbasis for repeated eigenvalues. An optional `method="diagonal"` returns the normalized diagonal of $P$, an eigenbasis-invariant alternative not used as the original paper metric.

Directions of large precision eigenvalues describe the learned kernel metric, not necessarily the eigenvectors of the expected output-gradient outer product. A low-rank precision matrix makes the network invariant to directions in its null space. Feature importance is expressed in the model's input coordinates, including any preprocessing.

## Examples and tests

- [Binary classification on handwritten digits](example_classification.ipynb)
- [Multiclass classification](examples/multiclass.py)
- [Regression](examples/regression.py)

Run `python -m pytest -q` for the automated tests. Legacy module imports remain supported.

## Citation

```bibtex
@article{DAGOSTINO2024106335,
title = {Learning active subspaces and discovering important features with Gaussian radial basis functions neural networks},
journal = {Neural Networks},
volume = {176},
pages = {106335},
year = {2024},
issn = {0893-6080},
doi = {https://doi.org/10.1016/j.neunet.2024.106335},
url = {https://www.sciencedirect.com/science/article/pii/S0893608024002594},
author = {Danny D’Agostino and Ilija Ilievski and Christine Annette Shoemaker},
keywords = {Explainable AI, Supervised learning, Dimensionality reduction, Feature selection, Radial Basis Function Neural Networks, Active subspace},
}
```
