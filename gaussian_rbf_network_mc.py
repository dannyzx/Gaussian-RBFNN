"""Backward-compatible multiclass classifier imports."""
from grbfnn import GaussianRBFNetworkMC

GaussianRBFNetworkC = GaussianRBFNetworkMC
__all__ = ["GaussianRBFNetworkMC", "GaussianRBFNetworkC"]
