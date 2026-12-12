import torch
from torch.nn import functional as F
from .base import GaussianRBFBase


class GaussianRBFNetworkC(GaussianRBFBase):
    """Binary classifier; forward returns probabilities (legacy API)."""
    def forward(self, X):
        return torch.sigmoid(self.logits(X))

    def evaluate_loss(self, y, y_hat):
        y = self._scalar_targets(y, y_hat)
        return F.binary_cross_entropy(y_hat, y) + self.regularization_loss()

    def training_loss(self, X, y):
        logits = self.logits(X)
        y = self._scalar_targets(y, logits)
        return F.binary_cross_entropy_with_logits(logits, y) + self.regularization_loss()
