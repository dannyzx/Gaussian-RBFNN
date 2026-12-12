import pytest
import torch
from torch.nn import functional as F
from grbfnn import GaussianRBFNetworkC, GaussianRBFNetworkMC, GaussianRBFNetworkR


def make(cls, learnable=False, **kwargs):
    torch.manual_seed(42)
    if cls is GaussianRBFNetworkMC:
        kwargs['n_outputs'] = 3
    return cls(0, None, 0, learnable, torch.randn(4, 3), **kwargs)


@pytest.mark.parametrize('cls', [GaussianRBFNetworkC, GaussianRBFNetworkMC, GaussianRBFNetworkR])
@pytest.mark.parametrize('learnable', [False, True])
def test_kernel_gradient_and_state(cls, learnable):
    model = make(cls, learnable).double()
    X = torch.randn(7, 3, dtype=torch.float64)
    P = model.compute_precision()
    diff = X[:, None, :] - model.centers[None, :, :]
    expected = torch.exp(-0.5 * torch.einsum('bmd,de,bme->bm', diff, P, diff))
    torch.testing.assert_close(model.rbf_features(X), expected)
    assert torch.linalg.eigvalsh(P).min() >= -1e-10
    y = torch.arange(7) % (3 if cls is GaussianRBFNetworkMC else 2)
    loss = model.training_loss(X, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert ('centers' in dict(model.named_parameters())) == learnable
    assert 'centers' in model.state_dict()
    clone = make(cls, learnable).double()
    clone.load_state_dict(model.state_dict())
    torch.testing.assert_close(model(X), clone(X))


def test_multiclass_loss():
    model = make(GaussianRBFNetworkMC)
    X = torch.randn(5, 3)
    y = torch.tensor([0, 1, 2, 0, 1])
    torch.testing.assert_close(model.training_loss(X, y), F.cross_entropy(model.logits(X), y))
    torch.testing.assert_close(model.predict_proba(X).sum(-1), torch.ones(5))


def test_binary_stable_loss():
    model = make(GaussianRBFNetworkC)
    X = torch.randn(5, 3)
    y = torch.tensor([0., 1., 0., 1., 1.])
    torch.testing.assert_close(model.training_loss(X, y), model.evaluate_loss(y, model(X)))


def test_regression_shapes():
    model = make(GaussianRBFNetworkR)
    X = torch.randn(5, 3)
    pred = model(X)
    torch.testing.assert_close(model.evaluate_loss(pred[:, None], pred), torch.tensor(0.))
    with pytest.raises(ValueError):
        model.evaluate_loss(torch.zeros(5, 2), pred)


def test_importance():
    model = make(GaussianRBFNetworkC)
    P = torch.tensor([[2., 1., 0.], [1., 2., 0.], [0., 0., 0.5]])
    scores, e, v = model.feature_importance(P)
    expected = v.abs() @ e
    torch.testing.assert_close(scores, expected / expected.sum())
    torch.testing.assert_close(model.feature_importance(P, method='diagonal')[0], P.diag()/P.trace())
    assert torch.equal(model.feature_importance(torch.zeros(3, 3))[0], torch.zeros(3))


def test_legacy_imports():
    from gaussian_rbf_network_c import GaussianRBFNetworkC as C
    from gaussian_rbf_network_mc import GaussianRBFNetworkC as MC
    from gaussian_rbf_network_r import GaussianRBFNetworkC as R
    assert (C, MC, R) == (GaussianRBFNetworkC, GaussianRBFNetworkMC, GaussianRBFNetworkR)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda():
    model = make(GaussianRBFNetworkMC).cuda().double()
    X = torch.randn(5, 3, device='cuda', dtype=torch.float64)
    model.training_loss(X, torch.arange(5, device='cuda') % 3).backward()
    assert model.centers.is_cuda
