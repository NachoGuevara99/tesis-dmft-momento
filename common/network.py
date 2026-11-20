import time

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax import grad, jit, lax, random

from common.activations import get_activation


def check_parameters(dt, tau, eta, gamma):
    """Raise an error if the integration is meaningless.

    Args:
        dt: integration step.
        tau: momentum time scale (0 for gradient flow).
        eta: learning rate.
        gamma: richness parameter.
    """
    if dt <= 0 or tau < 0 or eta <= 0 or gamma <= 0:
        raise ValueError('need dt > 0, tau >= 0, eta > 0, gamma > 0')
    if tau > 0 and dt >= 2.0 * tau:
        raise ValueError('unstable integration: need dt < 2 tau (dt=%g, tau=%g)' % (dt, tau))


def init_network(depth, N, D, c, key):
    """Random initial weights and momenta.

    Args:
        depth: number of hidden layers L.
        N: width.
        D: input dimension.
        c: variance of the initial momenta.
        key: JAX random key.
    Returns:
        params [W^0 (N, D), W^1..W^{L-1} (N, N), W^L (N,)], all N(0, 1);
        momenta with the same shapes, all N(0, c).
    """
    keys = random.split(key, 2 * (depth + 1))
    params = [random.normal(keys[0], (N, D))]
    for l in range(depth - 1):
        params.append(random.normal(keys[l + 1], (N, N)))
    params.append(random.normal(keys[depth], (N,)))
    sigma = jnp.sqrt(c)
    momenta = [sigma * random.normal(keys[depth + 1 + i], p.shape) for i, p in enumerate(params)]
    return params, momenta


def output(params, X, gamma, phi):
    """Network output f_mu = W^L . phi(h^L_mu) / (gamma N).

    Args:
        params: weights from init_network.
        X: inputs (D, n).
        gamma: richness parameter.
        phi: activation.
    Returns:
        f (n,).
    """
    D = X.shape[0]
    N = params[0].shape[0]
    L = len(params) - 1
    h = params[0] @ X / jnp.sqrt(D)
    for l in range(1, L):
        h = params[l] @ phi(h) / jnp.sqrt(N)
    return phi(h).T @ params[L] / (N * gamma)


def fields(params, X, phi, dphi):
    """Forward and backward fields of every hidden layer.

    Args:
        params: weights from init_network.
        X: inputs (D, n).
        phi, dphi: activation and its derivative.
    Returns:
        lists h, phi(h), z, g, each of length L; element l-1 is layer l, shape (N, n).
    """
    D, n = X.shape
    N = params[0].shape[0]
    L = len(params) - 1
    h = [None] * L
    h[0] = params[0] @ X / jnp.sqrt(D)
    for l in range(1, L):
        h[l] = params[l] @ phi(h[l - 1]) / jnp.sqrt(N)
    phi_h = [phi(x) for x in h]
    z = [None] * L
    g = [None] * L
    z[L - 1] = jnp.outer(params[L], jnp.ones(n))
    g[L - 1] = dphi(h[L - 1]) * z[L - 1]
    for l in range(L - 1, 0, -1):
        z[l - 1] = params[l].T @ g[l] / jnp.sqrt(N)
        g[l - 1] = dphi(h[l - 1]) * z[l - 1]
    return h, phi_h, z, g


def make_step(grad_loss, eta_N, tau, dt, scheme):
    """One integration step of tau theta'' + theta' = -eta N grad L.

    Args:
        grad_loss: gradient of the loss with respect to the weights.
        eta_N: learning rate times the width.
        tau: momentum time scale; 0 gives gradient flow.
        dt: integration step.
        scheme: 'explicit', 'semi_implicit' or 'midpoint' update of the weights.
    Returns:
        step(params, momenta) -> (params, momenta).
    """
    if tau == 0.0:
        def step(params, momenta):
            grads = grad_loss(params)
            return [p - dt * eta_N * g for p, g in zip(params, grads)], momenta
        return step
    mix = {'explicit': lambda old, new: old,
           'semi_implicit': lambda old, new: new,
           'midpoint': lambda old, new: 0.5 * (old + new)}[scheme]

    def step(params, momenta):
        grads = grad_loss(params)
        new_p, new_v = [], []
        for p, v, g in zip(params, momenta, grads):
            v_new = v + dt * (-v - eta_N * g) / tau
            new_p.append(p + dt * mix(v, v_new))
            new_v.append(v_new)
        return new_p, new_v
    return step


def train(X, y, depth, N, T, dt, eta, gamma, tau, c, activation='tanh', beta=0.8,
          scheme='midpoint', seed=0, center=True, save_every=1, save_fields=True,
          init=None, verbose=False):
    """Train a network with momentum and record its trajectory.

    Args:
        X: inputs (D, n).
        y: labels (n,).
        depth: number of hidden layers L.
        N: width.
        T: total training time.
        dt: integration step.
        eta: learning rate.
        gamma: richness parameter.
        tau: momentum time scale (0 for gradient flow).
        c: variance of the initial momenta.
        activation, beta: activation passed to get_activation.
        scheme: update of the weights, see make_step.
        seed: seed of the network initialization.
        center: train on f(theta) - f(theta(0)).
        save_every: number of steps between saved times.
        save_fields: also save the fields of every layer.
        init: optional (params, momenta) used instead of a random initialization.
        verbose: print the progress.
    Returns:
        dict with times (n_t,), residual (n_t, n) = y - f, loss (n_t,), loss_all_steps
        (number of steps,), diverged, divergence_step and, if save_fields, h, phi, z, g
        with shape (L, N, n_t, n).
    """
    D, n = X.shape
    phi, dphi, _ = get_activation(activation, beta)
    check_parameters(dt, tau, eta, gamma)
    if init is None:
        params, momenta = init_network(depth, N, D, c, random.PRNGKey(seed))
    else:
        params, momenta = list(init[0]), list(init[1])
    f0 = output(list(params), X, gamma, phi) if center else jnp.zeros(n)

    def residual_of(p):
        return y - (output(p, X, gamma, phi) - f0)

    def loss(p):
        return 0.5 * jnp.mean(residual_of(p) ** 2)

    def mean_sq(p):
        return jnp.mean(residual_of(p) ** 2)

    step = make_step(jit(grad(loss)), eta * N, tau, dt, scheme)
    n_blocks = max(1, int(round(int(round(T / dt)) / save_every)))
    n_steps = n_blocks * save_every
    n_t = n_blocks + 1

    def body(state, _):
        p, v = step(*state)
        return (p, v), mean_sq(p)

    run_block = jit(lambda p, v: lax.scan(body, (p, v), None, length=save_every))
    residual_jit = jit(residual_of)
    fields_jit = jit(lambda p: fields(p, X, phi, dphi))

    times = np.zeros(n_t)
    residual = np.zeros((n_t, n))
    losses = np.zeros(n_t)
    loss_all = np.full(n_steps, np.nan)
    rec = {k: np.zeros((depth, N, n_t, n)) for k in ('h', 'phi', 'z', 'g')} if save_fields else {}

    def record(i, k, p):
        r = np.array(residual_jit(p))
        times[i], residual[i], losses[i] = k * dt, r, float(np.mean(r ** 2))
        if save_fields:
            for name, values in zip(('h', 'phi', 'z', 'g'), fields_jit(p)):
                for l in range(depth):
                    rec[name][l, :, i, :] = np.array(values[l])

    diverged, divergence_step = False, None
    record(0, 0, params)
    n_saved = 1
    start = time.perf_counter()
    for b in range(n_blocks):
        (params, momenta), block_losses = run_block(params, momenta)
        block_losses = np.array(block_losses)
        loss_all[b * save_every:(b + 1) * save_every] = block_losses
        bad = np.flatnonzero(~np.isfinite(block_losses))
        if bad.size > 0:
            diverged, divergence_step = True, b * save_every + int(bad[0]) + 1
            break
        record(b + 1, (b + 1) * save_every, params)
        n_saved += 1
        if verbose and (b + 1) % max(1, n_blocks // 10) == 0:
            print('  block %d/%d  loss %.4e' % (b + 1, n_blocks, block_losses[-1]))
    if verbose:
        print('  training time %.1f s' % (time.perf_counter() - start))

    out = dict(times=times[:n_saved], residual=residual[:n_saved], loss=losses[:n_saved],
               loss_all_steps=loss_all, diverged=diverged, divergence_step=divergence_step)
    out.update({k: v[:, :, :n_saved, :] for k, v in rec.items()})
    return out


def empirical_kernel(field):
    """Two-time kernel K[t, mu, s, nu] = (1/N) sum_i field[i, t, mu] field[i, s, nu].

    Args:
        field: (N, n_t, n), for example phi(h^l) or g^l of one layer.
    Returns:
        K (n_t, n, n_t, n).
    """
    return np.einsum('itm,isn->tmsn', field, field) / field.shape[0]


def kernel_alignment(K1, K2):
    """Uncentered cosine alignment <K1, K2> / (|K1| |K2|) between two kernels.

    Args:
        K1, K2: arrays of the same shape.
    Returns:
        alignment (float).
    """
    return float(np.sum(K1 * K2) / np.sqrt(np.sum(K1 ** 2) * np.sum(K2 ** 2)))
