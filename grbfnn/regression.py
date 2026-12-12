from torch.nn import functional as F
from .base import GaussianRBFBase


class GaussianRBFNetworkR(GaussianRBFBase):
    """Scalar-output regression."""
    def forward(self, X):
        return self.logits(X)

    def evaluate_loss(self, y, y_hat):
        y = self._scalar_targets(y, y_hat)
        return F.mse_loss(y_hat, y) + self.regularization_loss()

    def training_loss(self, X, y):
        return self.evaluate_loss(y, self(X))
