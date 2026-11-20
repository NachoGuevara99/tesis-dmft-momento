import numpy as np

from dmft.momentum_kernels import d_t_kappa, output_weight


def ntk(Phi, G):
    """Neural tangent kernel K = sum_l G^{l+1} Phi^l.

    Args:
        Phi, G: lists of L+1 arrays (n_t, n, n_t, n), Phi[l] = Phi^l and G[l] = G^{l+1}.
    Returns:
        K (n_t, n, n_t, n).
    """
    K = np.zeros_like(Phi[0])
    for Phi_l, G_l in zip(Phi, G):
        K += G_l * Phi_l
    return K


def ntk_deformation(Phi, G, A, B):
    """sum_l (A^l G^{l+1} + Phi^l B^l), the term driven by the initial momentum.

    Args:
        Phi, G, A, B: lists of L+1 arrays (n_t, n, n_t, n), A[l] = A^l and B[l] = B^l.
    Returns:
        (n_t, n, n_t, n).
    """
    D = np.zeros_like(Phi[0])
    for Phi_l, G_l, A_l, B_l in zip(Phi, G, A, B):
        D += A_l * G_l + Phi_l * B_l
    return D


def solve_residual(y, Phi, G, A, B, dt, eta, gamma, tau, c):
    """Integrate the output equation with Euler steps and return R(t) = y - f(t).

    Args:
        y: labels (n,).
        Phi, G, A, B: lists of L+1 arrays (n_t, n, n_t, n), see ntk and ntk_deformation.
        dt: time step.
        eta, gamma, tau, c: training parameters.
    Returns:
        R (n_t, n), with R[0] = y.
    """
    n_t, n = Phi[0].shape[0], Phi[0].shape[1]
    t = np.arange(n_t) * dt
    K = ntk(Phi, G)
    W = output_weight(t, tau, dt)
    dtk = d_t_kappa(t, tau, c)
    if c == 0.0 or tau == 0.0:
        deformation = np.zeros((n_t, n))
    else:
        deformation = (1.0 / gamma) * np.einsum('ts,tmsn->tm', dtk, ntk_deformation(Phi, G, A, B))
    R = np.zeros((n_t, n))
    R[0] = y
    pref = eta / gamma ** 2 * dt / n
    for k in range(n_t - 1):
        learning = pref * np.einsum('s,sn,msn->m', W[k, :k + 1], R[:k + 1], K[k, :, :k + 1, :])
        R[k + 1] = R[k] - dt * (deformation[k] + learning)
    return R


def loss(R):
    """Loss (1/n) sum_mu R_mu(t)^2.

    Args:
        R: residual (n_t, n).
    Returns:
        loss (n_t,).
    """
    return np.mean(R ** 2, axis=1)
