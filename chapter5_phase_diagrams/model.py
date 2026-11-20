import math

import torch
import torch.nn as nn


class Erf(nn.Module):
    def forward(self, x):
        return torch.erf(x)


ACTIVATIONS = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'softplus': nn.Softplus, 'erf': Erf}


class ReadoutLinear(nn.Module):
    """Readout layer W x / N with W ~ N(0, 1).

    Args:
        in_features, out_features: layer sizes.
        bias: include a bias, initialized to zero.
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        nn.init.normal_(self.linear.weight, 0, 1)
        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return self.linear(x) / x.shape[-1]


class HiddenLinear(nn.Module):
    """Hidden layer W x / sqrt(fan_in) with W ~ N(0, 1).

    Args:
        in_features, out_features: layer sizes.
        bias: include a bias, initialized to zero.
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        nn.init.normal_(self.linear.weight, 0, 1)
        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return self.linear(x) / math.sqrt(x.shape[-1])


class MLP(nn.Module):
    """Fully connected network in the mean-field parametrization, output divided by gamma.

    Args:
        D: input dimension.
        width: width N.
        depth: depth of the network.
        gamma0: richness parameter gamma.
        nonlin: 'relu', 'tanh', 'softplus' or 'erf'.
        num_classes: output dimension.
    """
    def __init__(self, D, width, depth, gamma0, nonlin='relu', num_classes=10):
        super().__init__()
        self.gamma0 = gamma0
        layers = [HiddenLinear(D, width), ACTIVATIONS[nonlin]()]
        for _ in range(depth - 2):
            layers.extend([HiddenLinear(width, width), ACTIVATIONS[nonlin]()])
        layers.append(ReadoutLinear(width, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(torch.flatten(x, 1)) / self.gamma0


class CenteredModel(nn.Module):
    """f(theta) - f(theta(0)), with a frozen copy of the initial network.

    Args:
        model_class, args, kwargs: network class and its arguments.
    """
    def __init__(self, model_class, *args, **kwargs):
        super().__init__()
        self.model1 = model_class(*args, **kwargs)
        self.model2 = model_class(*args, **kwargs)
        self.model2.load_state_dict(self.model1.state_dict())
        for p in self.model2.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.model1(x) - self.model2(x)


def _center(K):
    n = K.shape[0]
    H = torch.eye(n, dtype=K.dtype, device=K.device) - 1.0 / n
    return H @ K @ H


def _hsic(A, B):
    return (A * B).sum() / (A.shape[0] - 1) ** 2


def cka(K1, K2):
    """Centered kernel alignment between two kernels.

    Args:
        K1, K2: kernels (n, n).
    Returns:
        CKA (float), nan if a kernel vanishes after centering.
    """
    K1c, K2c = _center(K1.float()), _center(K2.float())
    den = (_hsic(K1c, K1c) * _hsic(K2c, K2c)).sqrt()
    if den < 1e-12:
        return float('nan')
    return (_hsic(K1c, K2c) / den).item()


def last_hidden(model, X):
    """Activations of the last hidden layer of a CenteredModel.

    Args:
        model: CenteredModel.
        X: inputs (n, D).
    Returns:
        activations (n, N).
    """
    base = model.model1
    p = next(base.parameters())
    out = {}
    handle = base.net[-2].register_forward_hook(lambda mod, inp, o: out.__setitem__('h', o.detach()))
    base.eval()
    with torch.no_grad():
        base(X.to(device=p.device, dtype=p.dtype))
    base.train()
    handle.remove()
    return out['h']


def task_kernel(y_onehot):
    """Task kernel Y = y y^T.

    Args:
        y_onehot: one-hot labels (n, classes).
    Returns:
        Y (n, n).
    """
    y = y_onehot.float()
    return y @ y.T


def cka_task(model, X_probe, K_task):
    """CKA between the last hidden layer kernel and the task kernel.

    Args:
        model: CenteredModel.
        X_probe: probe inputs (n, D).
        K_task: task kernel (n, n).
    Returns:
        CKA (float).
    """
    H = last_hidden(model, X_probe)
    return cka(H @ H.T, K_task.to(H.device))


def index_stream(n_data, T_steps, batch_size, device, seed=0):
    """Indices of the training mini-batches, concatenated random permutations.

    Args:
        n_data: number of training images.
        T_steps: number of steps.
        batch_size: mini-batch size.
        device: torch device.
        seed: seed of the permutations.
    Returns:
        int32 tensor (T_steps * batch_size,).
    """
    g = torch.Generator(device='cpu').manual_seed(seed)
    total = T_steps * batch_size
    reps = total // n_data + 2
    idx = torch.cat([torch.randperm(n_data, generator=g) for _ in range(reps)])[:total]
    return idx.to(dtype=torch.int32, device=device)
