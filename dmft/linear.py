import numpy as np

from dmft.fields import operators
from dmft.momentum_kernels import time_grid, kappa
from dmft.output import solve_residual, loss


def _mat(X):
    n_t, n = X.shape[0], X.shape[1]
    return np.asarray(X).reshape(n_t * n, n_t * n)


def _ten(M, n_t, n):
    return M.reshape(n_t, n, n_t, n)


def linear_layer(H_prev, G_next, A_prev, B_l, R, t, dt, eta, gamma, tau, c):
    """One layer of the closed linear system, without sampling.

    With C = Op_h and D = Op_z of fields.operators,
    A^l = (I - CD)^{-1} C, B^{l-1} = (I - DC)^{-1} D,
    H^l = (I - CD)^{-1} [kappa H^{l-1} + C (kappa G^{l+1}) C^T] (I - CD)^{-T},
    G^l = (I - DC)^{-1} [kappa G^{l+1} + D (kappa H^{l-1}) D^T] (I - DC)^{-T}.

    Args:
        H_prev, G_next, A_prev, B_l: H^{l-1}, G^{l+1}, A^{l-1}, B^l, each (n_t, n, n_t, n).
        R: residual (n_t, n).
        t: times (n_t,).
        dt: time step.
        eta, gamma, tau, c: training parameters.
    Returns:
        H^l, G^l, A^l, B^{l-1}, each (n_t, n, n_t, n).
    """
    n_t, n = H_prev.shape[0], H_prev.shape[1]
    I = np.eye(n_t * n)
    Op_h, Op_z = operators(H_prev, G_next, A_prev, B_l, R, t, dt, eta, gamma, tau, c)
    C, D = _mat(Op_h), _mat(Op_z)
    kap = kappa(np.asarray(t), tau, c)
    cov_u = _mat(kap[:, None, :, None] * np.asarray(H_prev))
    cov_r = _mat(kap[:, None, :, None] * np.asarray(G_next))
    X_h = np.linalg.solve(I - C @ D, I)
    X_g = np.linalg.solve(I - D @ C, I)
    A_l = X_h @ C
    B_prev = X_g @ D
    H_l = X_h @ (cov_u + C @ cov_r @ C.T) @ X_h.T
    G_l = X_g @ (cov_r + D @ cov_u @ D.T) @ X_g.T
    H_l = 0.5 * (H_l + H_l.T)
    G_l = 0.5 * (G_l + G_l.T)
    return _ten(H_l, n_t, n), _ten(G_l, n_t, n), _ten(A_l, n_t, n), _ten(B_prev, n_t, n)


def solve_dmft_linear(Kx, y, depth, T, dt, eta, gamma, tau, c, num_iter=500, alpha=0.3,
                      tol=1e-8, verbose=False):
    """Solve the closed DMFT of a deep linear network by fixed-point iteration with mixing.

    Args:
        Kx: data kernel (n, n).
        y: labels (n,).
        depth: number of hidden layers L.
        T: total time.
        dt: time step.
        eta, gamma, tau, c: training parameters.
        num_iter: maximum number of iterations.
        alpha: mixing, X <- alpha X_new + (1 - alpha) X_old.
        tol: relative change of the kernels at which the iteration stops.
        verbose: print one line per iteration.
    Returns:
        dict with Phi (= H), G, A, B (lists of L+1 arrays (n_t, n, n_t, n), same
        conventions as solver.solve_dmft), R (n_t, n), times (n_t,), history
        (list of (n_t,)), changes (number of iterations,) and converged (bool).
    """
    n = Kx.shape[0]
    t, n_t = time_grid(T, dt)
    t = np.asarray(t)
    to_4d = lambda M: np.broadcast_to(np.asarray(M)[None, :, None, :], (n_t, n, n_t, n)).copy()
    H = [to_4d(Kx) for _ in range(depth + 1)]
    G = [to_4d(np.ones((n, n))) for _ in range(depth + 1)]
    zero = np.zeros((n_t, n, n_t, n))
    A = [zero.copy() for _ in range(depth + 1)]
    B = [zero.copy() for _ in range(depth + 1)]
    kw = dict(t=t, dt=dt, eta=eta, gamma=gamma, tau=tau, c=c)

    def residual(H_, G_, A_, B_):
        return solve_residual(np.asarray(y), H_, G_, A_, B_, dt=dt, eta=eta, gamma=gamma, tau=tau, c=c)

    history, changes, converged = [], [], False
    for it in range(num_iter):
        R = residual(H, G, A, B)
        history.append(loss(R))
        new_H, new_G, new_A, new_B = list(H), list(G), list(A), list(B)
        for l in range(1, depth + 1):
            new_H[l], new_G[l - 1], new_A[l], new_B[l - 1] = linear_layer(H[l - 1], G[l], A[l - 1], B[l], R, **kw)
        num = sum(np.sum((new_H[l] - H[l]) ** 2) for l in range(1, depth + 1))
        num += sum(np.sum((new_G[l] - G[l]) ** 2) for l in range(depth))
        den = sum(np.sum(H[l] ** 2) for l in range(1, depth + 1))
        den += sum(np.sum(G[l] ** 2) for l in range(depth))
        change = np.sqrt(num / (den + 1e-30))
        changes.append(change)
        for l in range(1, depth + 1):
            H[l] = alpha * new_H[l] + (1 - alpha) * H[l]
            A[l] = alpha * new_A[l] + (1 - alpha) * A[l]
        for l in range(0, depth):
            G[l] = alpha * new_G[l] + (1 - alpha) * G[l]
            B[l] = alpha * new_B[l] + (1 - alpha) * B[l]
        if verbose:
            print('  iteration %d/%d, change %.2e, loss(T) %.6f' % (it + 1, num_iter, change, history[-1][-1]),
                  flush=True)
        if change < tol:
            converged = True
            break
    R = residual(H, G, A, B)
    history.append(loss(R))
    return dict(Phi=H, G=G, A=A, B=B, R=R, times=t, history=history,
                changes=np.asarray(changes), converged=converged)
