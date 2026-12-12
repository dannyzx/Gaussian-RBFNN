"""Reproducible synthetic multiclass example."""
import torch
from grbfnn import GaussianRBFNetworkMC


def main():
    torch.manual_seed(42)
    X = torch.randn(300, 3)
    y = torch.bucketize(X[:, 0].contiguous(), torch.tensor([-0.4, 0.4]))
    X_train, X_test = X[:240], X[240:]
    y_train, y_test = y[:240], y[240:]
    model = GaussianRBFNetworkMC(
        1e-3, None, 1e-5, False, X_train[:20],
        n_outputs=3, initialization="scaled_identity",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(500):
        optimizer.zero_grad()
        model.training_loss(X_train, y_train).backward()
        optimizer.step()
    with torch.no_grad():
        print("Test accuracy:", (model(X_test).argmax(-1) == y_test).float().mean().item())
        print("Feature importance:", model.feature_importance()[0])


if __name__ == "__main__":
    main()
