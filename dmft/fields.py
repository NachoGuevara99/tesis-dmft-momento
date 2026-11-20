import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax import random

from dmft.momentum_kernels import m_of_t, memory, causal_mask


def covariance_root(cov, jitter=1e-6):
    """Square root V diag(sqrt(S)) of a covariance flattened to (n_t n, n_t n).

    Args:
        cov: covariance (n_t, n, n_t, n).
        jitter: added to the diagonal before the eigendecomposition.
    Returns:
        root (n_t n, n_t n), n_t, n.
    """
    n_t, n = cov.shape[0], cov.shape[1]
    S, V = jnp.linalg.eigh(cov.reshape((n_t * n, n_t * n)) + jitter * jnp.eye(n_t * n))
    S = S * (S > 0.0)
    return V @ jnp.diag(jnp.sqrt(S)), n_t, n


def sample_field(cov, t, tau, c, samples, key, jitter=1e-6):
    """Gaussian field with covariance kappa(t, s) cov, as u = v + sqrt(c) m(t) w.

    Args:
        cov: Phi^{l-1} or G^{l+1}, shape (n_t, n, n_t, n).
        t: times (n_t,).
        tau, c: momentum parameters.
        samples: number of samples.
        key: JAX random key.
        jitter: see covariance_root.
    Returns:
        field (samples, n_t, n).
    """
    root, n_t, n = covariance_root(cov, jitter)
    k1, k2 = random.split(key)
    v = (root @ random.normal(k1, (n_t * n, samples))).T.reshape((samples, n_t, n))
    if c == 0.0:
        return v
    w = (root @ random.normal(k2, (n_t * n, samples))).T.reshape((samples, n_t, n))
    m = jnp.asarray(m_of_t(np.asarray(t), tau))
    return v + jnp.sqrt(c) * m[None, :, None] * w


def operators(Phi_prev, G_next, A_prev, B_l, R, t, dt, eta, gamma, tau, c):
    """Linear operators acting on g and on phi(h) in the field equations.

    Op_h = kappa A^{l-1} + (eta/gamma) dt M(t, s) Delta_nu(s) Phi^{l-1},
    Op_z = kappa B^l + (eta/gamma) dt M(t, s) Delta_nu(s) G^{l+1}, with Delta = R/n.

    Args:
        Phi_prev, G_next, A_prev, B_l: Phi^{l-1}, G^{l+1}, A^{l-1}, B^l, each (n_t, n, n_t, n).
        R: residual y - f (n_t, n).
        t: times (n_t,).
        dt: time step.
        eta, gamma, tau, c: training parameters.
    Returns:
        Op_h, Op_z, each (n_t, n, n_t, n).
    """
    n_t, n = Phi_prev.shape[0], Phi_prev.shape[1]
    causal = jnp.asarray(causal_mask(n_t))
    kap = jnp.asarray(1.0 + c * np.outer(m_of_t(np.asarray(t), tau), m_of_t(np.asarray(t), tau)))
    mem = jnp.asarray(memory(np.asarray(t), tau))
    resp_h = jnp.einsum('ts,tmsn->tmsn', kap * causal, A_prev)
    resp_z = jnp.einsum('ts,tmsn->tmsn', kap * causal, B_l)
    pref = eta / gamma * dt / n
    Delta = jnp.asarray(R)
    learn_h = pref * jnp.einsum('ts,tmsn,sn->tmsn', mem, Phi_prev, Delta)
    learn_z = pref * jnp.einsum('ts,tmsn,sn->tmsn', mem, G_next, Delta)
    return resp_h + learn_h, resp_z + learn_z


def solve_fields(Phi_prev, G_next, A_prev, B_l, R, u, r, phi, dphi, t, dt,
                 eta, gamma, tau, c, num_step=500, tol=1e-8):
    """Fields h and z of one layer by fixed-point iteration.

    Args:
        Phi_prev, G_next, A_prev, B_l, R, t, dt, eta, gamma, tau, c: as in operators.
        u, r: Gaussian fields (samples, n_t, n).
        phi, dphi: activation and its derivative.
        num_step: maximum number of iterations.
        tol: relative change at which the iteration stops.
    Returns:
        h, z, each (samples, n_t, n).
    """
    Op_h, Op_z = operators(Phi_prev, G_next, A_prev, B_l, R, t, dt, eta, gamma, tau, c)
    h = u * 1.0
    z = r * 1.0
    for _ in range(num_step):
        g = z * dphi(h)
        h_new = u + jnp.einsum('ijk,mnjk->imn', g, Op_h)
        z_new = r + jnp.einsum('ijk,mnjk->imn', phi(h), Op_z)
        change = jnp.sqrt((jnp.sum((h_new - h) ** 2) + jnp.sum((z_new - z) ** 2))
                          / (jnp.sum(h ** 2) + jnp.sum(z ** 2) + 1e-30))
        h, z = h_new, z_new
        if change < tol:
            break
    return h, z


def kernels_from_fields(phi_h, g, samples):
    """Order parameters Phi = <phi(h) phi(h)> and G = <g g> over samples.

    Args:
        phi_h, g: (samples, n_t, n).
        samples: number of samples.
    Returns:
        Phi, G, each (n_t, n, n_t, n).
    """
    Phi = jnp.einsum('ijk,ilm->jklm', phi_h, phi_h) / samples
    G = jnp.einsum('ijk,ilm->jklm', g, g) / samples
    return Phi, G
