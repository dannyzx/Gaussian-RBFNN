from torch.nn import functional as F
from .base import GaussianRBFBase


class GaussianRBFNetworkMC(GaussianRBFBase):
    """Multiclass classifier; forward returns log probabilities."""
    def __init__(self, gaussian_regularizer, centers_regularizer,
                 weights_regularizer, learnable_centers, centers, device=None,
                 *, n_outputs, initialization="normal"):
        super().__init__(gaussian_regularizer, centers_regularizer,
                         weights_regularizer, learnable_centers, centers, device,
                         n_outputs=n_outputs, initialization=initialization)

    def forward(self, X):
        return F.log_softmax(self.logits(X), dim=-1)

    def predict_proba(self, X):
        return self(X).exp()

    def evaluate_loss(self, y, y_hat):
        if y.ndim != 1 or y.shape[0] != y_hat.shape[0]:
            raise ValueError("targets must be a vector of class indices")
        return F.nll_loss(y_hat, y) + self.regularization_loss()

    def training_loss(self, X, y):
        return self.evaluate_loss(y, self(X))
