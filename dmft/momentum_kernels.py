import numpy as np


def time_grid(T, dt):
    """Time grid t_k = k dt.

    Args:
        T: total time.
        dt: time step.
    Returns:
        t (n_t,), n_t = round(T/dt).
    """
    n_t = int(round(T / dt))
    return np.arange(n_t) * dt, n_t


def causal_mask(n_t, diagonal=True):
    """Lower-triangular mask, 1 where s <= t (or s < t).

    Args:
        n_t: number of times.
        diagonal: include s = t.
    Returns:
        mask (n_t, n_t).
    """
    t = np.arange(n_t)[:, None]
    s = np.arange(n_t)[None, :]
    return (s <= t).astype(np.float64) if diagonal else (s < t).astype(np.float64)


def m_of_t(t, tau):
    """m(t) = tau (1 - exp(-t/tau)), zero for tau = 0.

    Args:
        t: times (n_t,).
        tau: momentum time scale.
    Returns:
        m (n_t,).
    """
    if tau == 0.0:
        return np.zeros_like(t)
    return tau * (1.0 - np.exp(-t / tau))


def kappa(t, tau, c):
    """kappa(t, s) = 1 + c m(t) m(s), covariance of the effective initialization.

    Args:
        t: times (n_t,).
        tau: momentum time scale.
        c: variance of the initial momenta.
    Returns:
        kappa (n_t, n_t).
    """
    m = m_of_t(t, tau)
    return 1.0 + c * np.outer(m, m)


def d_t_kappa(t, tau, c):
    """Causal d kappa(t, s)/dt = c exp(-t/tau) m(s).

    Args:
        t: times (n_t,).
        tau: momentum time scale.
        c: variance of the initial momenta.
    Returns:
        d_t kappa (n_t, n_t), zero for s > t.
    """
    if tau == 0.0 or c == 0.0:
        return np.zeros((len(t), len(t)))
    m = m_of_t(t, tau)
    return c * np.exp(-t / tau)[:, None] * m[None, :] * causal_mask(len(t))


def memory(t, tau):
    """Causal memory kernel M(t, s) = 1 - exp((s - t)/tau).

    Args:
        t: times (n_t,).
        tau: momentum time scale; for tau = 0, M = 1 for s < t.
    Returns:
        M (n_t, n_t).
    """
    n_t = len(t)
    causal = causal_mask(n_t)
    if tau == 0.0:
        return causal - np.eye(n_t)
    diff = t[None, :] - t[:, None]
    return (1.0 - np.exp(diff / tau)) * causal


def output_weight(t, tau, dt):
    """Weight exp((s - t)/tau)/tau of the error history in the output equation.

    Each row is rescaled so that sum_s dt W(t, s) = 1 - exp(-t/tau) exactly.

    Args:
        t: times (n_t,).
        tau: momentum time scale; for tau = 0, W = identity/dt.
        dt: time step.
    Returns:
        W (n_t, n_t).
    """
    n_t = len(t)
    if tau == 0.0:
        return np.eye(n_t) / dt
    diff = t[None, :] - t[:, None]
    W = np.exp(diff / tau) / tau * causal_mask(n_t)
    discrete = W.sum(axis=1) * dt
    exact = 1.0 - np.exp(-t / tau)
    factor = np.divide(exact, discrete, out=np.zeros_like(exact), where=discrete > 0)
    return W * factor[:, None]
