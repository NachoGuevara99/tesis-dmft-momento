import sys

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax import random

from dmft.momentum_kernels import time_grid
from dmft.fields import sample_field, solve_fields, kernels_from_fields
from dmft.responses import solve_responses
from dmft.output import solve_residual, loss


def _mc_kernel(H, f, key, samples):
    S, V = jnp.linalg.eigh(H)
    S = S * (S > 0.0)
    h = V @ (jnp.sqrt(S)[:, None] * random.normal(key, (H.shape[0], samples)))
    fh = f(h)
    return fh @ fh.T / samples


def initial_kernels(Kx, depth, n_t, phi, dphi, samples=2000, seed=0):
    """Kernels of the untrained network, constant in (t, s).

    Args:
        Kx: data kernel (n, n).
        depth: number of hidden layers L.
        n_t: number of times.
        phi, dphi: activation and its derivative.
        samples: Monte Carlo samples.
        seed: random seed.
    Returns:
        Phi, G: lists of L+1 arrays (n_t, n, n_t, n), Phi[l] = Phi^l, G[l] = G^{l+1}.
    """
    n = Kx.shape[0]
    key = random.PRNGKey(seed)
    Phi_2d = [jnp.asarray(Kx)]
    H = jnp.asarray(Kx)
    for _ in range(depth):
        key, sub = random.split(key)
        H = _mc_kernel(H, phi, sub, samples)
        Phi_2d.append(H)
    G_layer = [None] * (depth + 2)
    G_layer[depth + 1] = jnp.ones((n, n))
    for l in range(depth, 0, -1):
        key, sub = random.split(key)
        G_layer[l] = _mc_kernel(Phi_2d[l - 1], dphi, sub, samples) * G_layer[l + 1]
    to_4d = lambda M: jnp.broadcast_to(M[None, :, None, :], (n_t, n, n_t, n)).copy()
    return [to_4d(Phi_2d[l]) for l in range(depth + 1)], [to_4d(G_layer[l + 1]) for l in range(depth + 1)]


def solve_dmft(Kx, y, depth, T, dt, eta, gamma, tau, c, phi, dphi, ddphi, samples=1000,
               num_iter=20, alpha=0.7, batch_size=8, seed=0, verbose=False,
               save_history=True, save_fields=False):
    """Solve the DMFT with momentum by alternating Monte Carlo and fixed-point updates.

    Args:
        Kx: data kernel (n, n).
        y: labels (n,).
        depth: number of hidden layers L.
        T: total time.
        dt: time step.
        eta, gamma, tau, c: training parameters.
        phi, dphi, ddphi: activation and its first two derivatives.
        samples: samples of the effective neuron per layer.
        num_iter: fixed-point iterations.
        alpha: mixing, X <- alpha X_new + (1 - alpha) X_old.
        batch_size: samples per batch in the response kernels.
        seed: random seed.
        verbose: print the progress.
        save_history: record the loss of every iteration.
        save_fields: also return the fields h and z of the last iteration.
    Returns:
        dict with Phi, G, A, B (lists of L+1 arrays (n_t, n, n_t, n); Phi[0] = Kx,
        G[L] = 1, A[0] = B[L] = 0), R (n_t, n), times (n_t,), history (list of (n_t,)),
        h_edges (list of L arrays (samples, n, 2) with h at t = 0 and t = T) and, if
        save_fields, fields (list of L dicts with h and z).
    """
    n = Kx.shape[0]
    t, n_t = time_grid(T, dt)
    t = jnp.asarray(t)
    key = random.PRNGKey(seed)
    Phi, G = initial_kernels(Kx, depth, n_t, phi, dphi, samples=2000, seed=seed)
    zero = jnp.zeros((n_t, n, n_t, n))
    A = [zero] * (depth + 1)
    B = [zero] * (depth + 1)
    h_edges = [None] * depth
    fields_out = [None] * depth
    history = []
    kw = dict(t=t, dt=dt, eta=eta, gamma=gamma, tau=tau, c=c)

    def residual(Phi_, G_, A_, B_):
        return solve_residual(np.asarray(y), [np.asarray(x) for x in Phi_], [np.asarray(x) for x in G_],
                              [np.asarray(x) for x in A_], [np.asarray(x) for x in B_],
                              dt=dt, eta=eta, gamma=gamma, tau=tau, c=c)

    for it in range(num_iter):
        R = residual(Phi, G, A, B)
        if save_history:
            history.append(loss(R))
        R_j = jnp.asarray(R)
        new_Phi, new_G, new_A, new_B = list(Phi), list(G), list(A), list(B)
        for l in range(1, depth + 1):
            if verbose:
                sys.stdout.write('\r  iteration %d/%d, layer %d/%d ' % (it + 1, num_iter, l, depth))
                sys.stdout.flush()
            Phi_prev, G_next, A_prev, B_l = Phi[l - 1], G[l], A[l - 1], B[l]
            key, k1, k2 = random.split(key, 3)
            u = sample_field(Phi_prev, t, tau, c, samples, k1)
            r = sample_field(G_next, t, tau, c, samples, k2)
            h, z = solve_fields(Phi_prev, G_next, A_prev, B_l, R_j, u, r, phi, dphi, **kw)
            Phi_l, G_l = kernels_from_fields(phi(h), z * dphi(h), samples)
            if it == num_iter - 1:
                h_np = np.asarray(h)
                h_edges[l - 1] = np.stack([h_np[:, 0, :], h_np[:, -1, :]], axis=-1)
                if save_fields:
                    fields_out[l - 1] = dict(h=h_np, z=np.asarray(z))
            A_l, B_prev = solve_responses(Phi_prev, G_next, A_prev, B_l, R_j, h, z, phi, dphi, ddphi,
                                          batch_size=batch_size, **kw)
            new_Phi[l], new_G[l - 1], new_A[l], new_B[l - 1] = Phi_l, G_l, A_l, B_prev
        for l in range(1, depth + 1):
            Phi[l] = alpha * new_Phi[l] + (1 - alpha) * Phi[l]
            A[l] = alpha * new_A[l] + (1 - alpha) * A[l]
        for l in range(0, depth):
            G[l] = alpha * new_G[l] + (1 - alpha) * G[l]
            B[l] = alpha * new_B[l] + (1 - alpha) * B[l]

    R = residual(Phi, G, A, B)
    if save_history:
        history.append(loss(R))
    if verbose:
        print()
    out = dict(Phi=Phi, G=G, A=A, B=B, R=R, times=np.asarray(t), history=history, h_edges=h_edges)
    if save_fields:
        out['fields'] = fields_out
    return out


def hidden_layers(kernels, kind):
    """Drop the boundary entry: Phi -> [Phi^1..Phi^L], G -> [G^1..G^L].

    Args:
        kernels: list Phi or G returned by solve_dmft.
        kind: 'Phi' or 'G'.
    Returns:
        list of L arrays, aligned with the hidden layers of common.network.
    """
    if kind == 'Phi':
        return list(kernels[1:])
    if kind == 'G':
        return list(kernels[:-1])
    raise ValueError("kind must be 'Phi' or 'G'")
