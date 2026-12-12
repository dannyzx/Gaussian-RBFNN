"""Shared Gaussian radial basis features and spectral interpretation."""
import math
import torch
from torch import nn


class GaussianRBFBase(nn.Module):
    def __init__(self, gaussian_regularizer, centers_regularizer,
                 weights_regularizer, learnable_centers, centers, device=None,
                 *, n_outputs=None, initialization="normal"):
        super().__init__()
        centers = torch.as_tensor(centers, device=device)
        if centers.ndim != 2 or min(centers.shape) == 0:
            raise ValueError("centers must have shape (n_centers, n_features)")
        if not centers.is_floating_point():
            centers = centers.to(torch.get_default_dtype())
        if not torch.isfinite(centers).all():
            raise ValueError("centers must be finite")
        centers = centers.detach().clone()
        self.n_centers, self.n_features = centers.shape
        self.learnable_centers = bool(learnable_centers)
        self.gaussian_regularizer = self._regularizer(gaussian_regularizer)
        self.centers_regularizer = (self._regularizer(centers_regularizer)
                                    if self.learnable_centers else 0.0)
        self.weights_regularizer = self._regularizer(weights_regularizer)
        if self.learnable_centers:
            self.centers = nn.Parameter(centers)
        else:
            self.register_buffer("centers", centers)
        indices = torch.tril_indices(self.n_features, self.n_features,
                                     device=centers.device)
        self.register_buffer("_tril_indices", indices, persistent=False)
        options = dict(device=centers.device, dtype=centers.dtype)
        if initialization == "normal":
            elements = torch.randn(indices.shape[1], **options)
        elif initialization == "scaled_identity":
            elements = (indices[0] == indices[1]).to(centers.dtype)
            elements = elements / math.sqrt(self.n_features)
        else:
            raise ValueError("unknown initialization")
        self.precision_elements = nn.Parameter(elements)
        if n_outputs is not None and (not isinstance(n_outputs, int) or n_outputs < 2):
            raise ValueError("n_outputs must be an integer >= 2")
        self.n_outputs = n_outputs
        shape = (self.n_centers,) if n_outputs is None else (self.n_centers, n_outputs)
        self.weights = nn.Parameter(torch.randn(shape, **options))

    @staticmethod
    def _regularizer(value):
        value = 0.0 if value is None else float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("regularizers must be finite and nonnegative")
        return value

    @property
    def device(self):
        return self.weights.device

    def compute_factor(self, precision_elements=None):
        elements = self.precision_elements if precision_elements is None else precision_elements
        L = elements.new_zeros((self.n_features, self.n_features))
        i, j = self._tril_indices.to(elements.device)
        L[i, j] = elements
        return L

    def compute_precision(self, precision_elements=None):
        L = self.compute_factor(precision_elements)
        return L @ L.T

    def rbf_features(self, X):
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("X must have shape (batch, n_features)")
        L = self.compute_factor()
        diff = (X @ L)[:, None, :] - (self.centers @ L)[None, :, :]
        return torch.exp(-0.5 * diff.square().sum(dim=-1))

    def logits(self, X):
        return self.rbf_features(X) @ self.weights

    def regularization_loss(self):
        return (self.gaussian_regularizer * self.precision_elements.norm()
                + self.centers_regularizer * self.centers.norm()
                + self.weights_regularizer * self.weights.norm())

    @staticmethod
    def _scalar_targets(y, prediction):
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
        if y.shape != prediction.shape:
            raise ValueError("target and prediction shapes must match")
        return y.to(dtype=prediction.dtype)

    def feature_importance(self, precision_matrix=None, *, method="spectral"):
        """Return normalized scores and ascending eigenpairs; zero P gives zero scores.

        spectral: original absolute-eigenvector weighting from the paper.
        diagonal: optional eigenbasis-invariant alternative, not the paper metric.
        """
        P = self.compute_precision() if precision_matrix is None else precision_matrix
        eigenvalues, eigenvectors = torch.linalg.eigh(P)
        eigenvalues = eigenvalues.clamp_min(0)
        if method == "spectral":
            scores = eigenvectors.abs() @ eigenvalues
        elif method == "diagonal":
            scores = P.diagonal().clamp_min(0)
        else:
            raise ValueError("unknown importance method")
        total = scores.sum()
        scores = scores / torch.where(total > 0, total, torch.ones_like(total))
        return scores, eigenvalues, eigenvectors
