"""Backward-compatible regression imports."""
from grbfnn import GaussianRBFNetworkR

GaussianRBFNetworkC = GaussianRBFNetworkR
__all__ = ["GaussianRBFNetworkR", "GaussianRBFNetworkC"]
