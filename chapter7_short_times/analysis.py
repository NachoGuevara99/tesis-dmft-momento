import os

import numpy as np

T_EXTRAP = 0.12
SAT_EXTRAP = 0.005
DEGREE_MAX = 4
DEGREE_MIN = 3
N_DEGREE_MAX = 8
N_T_EXTRAP = 12


def load_runs(folders):
    """Merge the results.npz of several measure_network.py runs that differ only in their seeds.

    Args:
        folders: output folders of measure_network.py.
    Returns:
        seeds (n_seeds,), points {(tau, c): dict(t, dPhi (n_seeds, 4, n_t, n, n), Phi0)}, X, y, Kx.
    """
    ds = [np.load(os.path.join(f, 'results.npz')) for f in folders]
    seeds = np.concatenate([d['seeds'] for d in ds])
    if len(np.unique(seeds)) != len(seeds):
        raise RuntimeError('repeated seeds among the runs')
    points = {}
    for it, tau in enumerate(ds[0]['taus']):
        t = ds[0]['t_tau%d' % it]
        for ic, c in enumerate(ds[0]['cs']):
            suffix = 'c%d_tau%d' % (ic, it)
            points[(float(tau), float(c))] = dict(
                t=t, dPhi=np.concatenate([d['dPhi_' + suffix] for d in ds]).astype(np.float64),
                Phi0=np.concatenate([d['Phi0_' + suffix] for d in ds]))
    return seeds, points, ds[0]['X'], ds[0]['y'], ds[0]['Kx']


def finite_seeds(dPhi):
    """Mask of the seeds whose four runs did not diverge.

    Args:
        dPhi: (n_seeds, 4, n_t, n, n).
    Returns:
        boolean mask (n_seeds,).
    """
    return np.isfinite(dPhi).all(axis=(1, 2, 3, 4))


def psi_at_tmin(point, c):
    """Psi of the networks at the first saved time, <dPhi(t_min)>/(c t_min^2).

    Args:
        point: dict with t and dPhi (see load_runs).
        c: variance of the initial momenta.
    Returns:
        t_min, number of seeds, mean (n, n), standard error (n, n), Q per seed (n_seeds, n, n).
    """
    t0 = point['t'][0]
    ok = finite_seeds(point['dPhi'])
    Q = point['dPhi'][ok][:, :, 0].mean(1) / (c * t0 ** 2)
    n = len(Q)
    return t0, n, Q.mean(0), Q.std(0, ddof=1) / np.sqrt(n), Q


def extrapolation_times(t, tau, c):
    """Times and degree of the polynomial fit for the extrapolation to t -> 0.

    Uses t/tau <= 0.12 and 0.2 c m(t)^2 <= 0.005; degree 4 with at least 8 times,
    otherwise 3, and never fewer than 4 times.

    Args:
        t: saved times (n_t,).
        tau, c: momentum parameters.
    Returns:
        indices of the times, degree.
    """
    m = tau * (1 - np.exp(-t / tau))
    sel = np.where((t / tau <= T_EXTRAP + 1e-9) & (0.2 * c * m ** 2 <= SAT_EXTRAP))[0]
    if len(sel) < DEGREE_MIN + 1:
        sel = np.arange(DEGREE_MIN + 1)
    return sel, (DEGREE_MAX if len(sel) >= N_DEGREE_MAX else DEGREE_MIN)


def psi_extrapolated_seeds(Q, t, tau, c):
    """Fit Q(t) = Psi + a t + ... per seed and entry; the intercept is Psi at t -> 0.

    Args:
        Q: dPhi/(c t^2) per seed (n_seeds, n_t, n, n).
        t: times (n_t,).
        tau, c: momentum parameters.
    Returns:
        Psi per seed (n_seeds, n, n), coefficients (degree+1, n_seeds, n, n), indices of the times.
    """
    sel, degree = extrapolation_times(t, tau, c)
    A = np.vstack([t[sel] ** p for p in range(degree + 1)]).T
    n_s, _, n, _ = Q.shape
    Y = Q[:, sel].transpose(1, 0, 2, 3).reshape(len(sel), -1)
    coef = np.linalg.lstsq(A, Y, rcond=None)[0].reshape(degree + 1, n_s, n, n)
    return coef[0], coef, sel


def psi_extrapolated(point, tau, c):
    """Psi of the networks extrapolated to t -> 0, averaged over seeds.

    Args:
        point: dict with t and dPhi (see load_runs).
        tau, c: momentum parameters.
    Returns:
        mean (n, n), standard error (n, n), Psi per seed (n_seeds, n, n).
    """
    ok = finite_seeds(point['dPhi'])
    t = point['t'][:N_T_EXTRAP]
    Q = point['dPhi'][ok][:, :, :N_T_EXTRAP].mean(1) / (c * t[None, :, None, None] ** 2)
    H = psi_extrapolated_seeds(Q, t, tau, c)[0]
    return H.mean(0), H.std(0, ddof=1) / np.sqrt(len(H)), H


SIGN_P0 = np.array([1.0, 1.0, -1.0, -1.0])
T_MAX_C1 = 0.12
EPS_FIT = 0.3


def c1_per_seed(point, tau):
    """Linear coefficient C^(1) of each seed, from the part of the quadruple odd in P(0).

    I(t) = [dPhi(+,+) + dPhi(+,-) - dPhi(-,+) - dPhi(-,-)]/4 is fitted with
    a1 t + a2 t^2 + a3 t^3 for t/tau <= 0.12; C^(1) is a1.

    Args:
        point: dict with t and dPhi (see load_runs).
        tau: momentum time scale.
    Returns:
        C^(1) per seed (n_seeds, n, n), indices of the times used.
    """
    dPhi, t = point['dPhi'], point['t']
    I = np.einsum('k,nktij->ntij', SIGN_P0, dPhi[finite_seeds(dPhi)]) / 4
    sel = np.flatnonzero(t / tau <= T_MAX_C1 + 1e-9)
    A = np.vstack([t[sel] ** k for k in (1, 2, 3)]).T
    n_s, _, n, _ = I.shape
    Y = I[:, sel].transpose(1, 0, 2, 3).reshape(len(sel), -1)
    a = np.linalg.lstsq(A, Y, rcond=None)[0].reshape(3, n_s, n, n)
    return a[0], sel


def threshold_time(t, eps, q=0.1):
    """First time from which eps stays above q, interpolated in log scale.

    Args:
        t: times (n_t,).
        eps: relative error (n_t,).
        q: threshold.
    Returns:
        time (float), nan if eps never reaches q.
    """
    above = eps >= q
    if not above.any():
        return np.nan
    i = len(eps) - np.argmax(~above[::-1]) if not above.all() else 0
    if i == 0 or i >= len(eps):
        return t[min(i, len(t) - 1)]
    lt = np.interp(np.log(q), np.log(eps[i - 1:i + 1]), np.log(t[i - 1:i + 1]))
    return float(np.exp(lt))


def validity(point, tau, c, psi_theory):
    """How long <dPhi(t)> = c t^2 Psi holds.

    Args:
        point: dict with t and dPhi (see load_runs).
        tau, c: momentum parameters.
        psi_theory: theoretical Psi^L (n, n).
    Returns:
        dict with t, eps (relative error against the extrapolated Psi of the same networks),
        eps_theory (against psi_theory), growth ||<dPhi(t)>||, parabola c t^2 ||Psi||,
        t10 and t10_theory (first time with error >= 0.1), n_seeds.
    """
    t = point['t']
    ok = finite_seeds(point['dPhi'])
    dPhi = point['dPhi'][ok]
    mean = dPhi.mean(axis=(0, 1))
    tt = t[:N_T_EXTRAP]
    Q = dPhi[:, :, :N_T_EXTRAP].mean(1) / (c * tt[None, :, None, None] ** 2)
    Psi = psi_extrapolated_seeds(Q, tt, tau, c)[0].mean(0)
    par = c * t[:, None, None] ** 2 * Psi[None]
    eps = np.linalg.norm(mean - par, axis=(1, 2)) / np.linalg.norm(par, axis=(1, 2))
    par_t = c * t[:, None, None] ** 2 * psi_theory[None]
    eps_t = np.linalg.norm(mean - par_t, axis=(1, 2)) / np.linalg.norm(par_t, axis=(1, 2))
    return dict(t=t, eps=eps, eps_theory=eps_t, growth=np.linalg.norm(mean, axis=(1, 2)),
                parabola=c * t ** 2 * np.linalg.norm(Psi), t10=threshold_time(t, eps, 0.1),
                t10_theory=threshold_time(t, eps_t, 0.1), n_seeds=int(ok.sum()))


def fit_validity(results):
    """Fit eps ~ b t/tau + a c t^2 over all points with eps <= 0.3, weights 1/eps.

    Args:
        results: list of (tau, c, validity dict).
    Returns:
        b, a.
    """
    X, Y = [], []
    for tau, c, r in results:
        sel = r['eps'] <= EPS_FIT
        X.append(np.c_[r['t'][sel] / tau, c * r['t'][sel] ** 2])
        Y.append(r['eps'][sel])
    X, Y = np.vstack(X), np.concatenate(Y)
    w = 1 / Y
    b, a = np.linalg.lstsq(X * w[:, None], Y * w, rcond=None)[0]
    return b, a


N_BLOCKS = 32
METRICS = ('KA', 'CKA')


def blocks(x, seeds):
    """Sum of x over the seeds of each jackknife block (seed mod 32), and the count per block.

    Args:
        x: values per seed (n_seeds, ...).
        seeds: seed numbers (n_seeds,).
    Returns:
        sums (32, ...), counts (32,).
    """
    i = np.asarray(seeds, dtype=int) % N_BLOCKS
    B = np.zeros((N_BLOCKS,) + x.shape[1:])
    np.add.at(B, i, x)
    return B, np.bincount(i, minlength=N_BLOCKS)


def without_block(B, counts, b):
    """Average over all seeds except those of block b.

    Args:
        B, counts: output of blocks.
        b: block to leave out.
    Returns:
        average (...).
    """
    return (B.sum(0) - B[b]) / (counts.sum() - counts[b])


def jackknife_error(values):
    """Jackknife error from the values obtained leaving out each block.

    Args:
        values: (32, ...).
    Returns:
        error (...).
    """
    return np.sqrt((N_BLOCKS - 1) / N_BLOCKS * np.sum((values - values.mean(0)) ** 2, axis=0))


def _transform(metric, n):
    H = np.eye(n) - np.ones((n, n)) / n
    return (lambda M: M) if metric == 'KA' else (lambda M: H @ M @ H)


def directions(Phi0, y):
    """Initial alignment and the direction dir such that alpha = <Psi, dir>.

    dir = (Y_hat - A(0) Phi0_hat)/|Phi0|, uncentered (KA) and centered (CKA).

    Args:
        Phi0: initial kernel of the last hidden layer (n, n).
        y: labels (n,).
    Returns:
        {metric: (A(0), dir (n, n))}.
    """
    Y = np.outer(y, y)
    out = {}
    for v in METRICS:
        tr = _transform(v, len(y))
        F0, Yt = tr(Phi0), tr(Y)
        Yv = Yt / np.linalg.norm(Yt)
        n0 = np.linalg.norm(F0)
        A0 = float(np.sum(F0 * Yv) / n0)
        out[v] = (A0, (Yv - A0 * F0 / n0) / n0)
    return out


def t10_index(t, tau, c):
    """Index of the last saved time with t/tau + 0.2 c t^2 <= 0.1.

    Args:
        t: times (n_t,).
        tau, c: momentum parameters.
    Returns:
        index (int).
    """
    return int(np.where(t / tau + 0.2 * c * t ** 2 <= 0.1)[0].max())


def cosine(M, Yv):
    """Cosine between kernels M (..., n, n) and the normalized task kernel Yv (n, n).

    Args:
        M: kernels (..., n, n).
        Yv: normalized task kernel (n, n).
    Returns:
        cosines (...).
    """
    return np.sum(M * Yv, axis=(-2, -1)) / np.linalg.norm(M, axis=(-2, -1))


def network_alignment(point, seeds, y, tau, c):
    """Alignment of the kernel averaged over seeds and runs, A(t) = A(<Phi(t)>), with jackknife errors.

    Args:
        point: dict with t, dPhi and Phi0 (see load_runs).
        seeds: seed numbers (n_seeds,).
        y: labels (n,).
        tau, c: momentum parameters.
    Returns:
        dict with t, k10, k5 (index of t_10/2), n, n_div, the blocks of Phi0 (B0, c0),
        seeds and, per metric, A0, A(t), A(t) - A0 and (A(t) - A0)/(c t^2) with their
        errors, the values at t_10 and t_10/2, and the leave-one-block-out values at t_10.
    """
    ok = finite_seeds(point['dPhi'])
    t, s = point['t'], np.asarray(seeds)[ok]
    B0, c0 = blocks(point['Phi0'][ok].astype(np.float64), s)
    BF, _ = blocks(point['dPhi'][ok].mean(1), s)
    k10 = t10_index(t, tau, c)
    k5 = int(np.argmin(np.abs(t - t[k10] / 2)))
    n_y = len(y)
    Y = np.outer(y, y)
    n = int(c0.sum())
    r = dict(t=t, k10=k10, k5=k5, n=n, n_div=int((~ok).sum()), B0=B0, c0=c0, seeds=s)
    f2 = c * t ** 2
    for v in METRICS:
        tr = _transform(v, n_y)
        Yv = tr(Y) / np.linalg.norm(tr(Y))

        def measure(P0, dF):
            return cosine(tr(P0), Yv), cosine(tr(P0[None] + dF), Yv)

        A0, A = measure(B0.sum(0) / n, BF.sum(0) / n)
        J0 = np.zeros(N_BLOCKS)
        JA = np.zeros((N_BLOCKS, len(t)))
        for b in range(N_BLOCKS):
            J0[b], JA[b] = measure(without_block(B0, c0, b), without_block(BF, c0, b))
        dA, Jd = A - A0, JA - J0[:, None]
        e_d = jackknife_error(Jd)
        m, e = dA / f2, e_d / f2
        r[v] = dict(A0=A0, A0_err=jackknife_error(J0), A=A, A_err=jackknife_error(JA), dA=dA, dA_err=e_d,
                    curve=m, curve_err=e, alpha10=m[k10], err10=e[k10], alpha5=m[k5], err5=e[k5],
                    jack10=Jd[:, k10] / f2[k10])
    return r


def theory_alpha(terms, theory_seeds, net, y, same_width):
    """Theoretical alpha = <Psi^L, dir>, with Phi0 from the networks, and its jackknife error.

    Args:
        terms: the five terms of Psi^L per seed (n_seeds, 5, n, n), from psi_theory.py.
        theory_seeds: their seeds (n_seeds,).
        net: output of network_alignment.
        y: labels (n,).
        same_width: the theory was computed at the width of the networks; then Psi^L is
            averaged over the same seeds as Phi0.
    Returns:
        dict with n (seeds used) and, per metric, A0, alpha, err, per_term (5,), phi1 (term 3),
        phi2 (terms 1, 2, 4, 5) and z_diff, the difference network - theory in units of its error.
    """
    T, s = terms, theory_seeds
    if same_width:
        idx = {int(x): i for i, x in enumerate(s)}
        sel = [idx[int(x)] for x in net['seeds']]
        T, s = T[sel], s[sel]
    BT, cT = blocks(T, s)
    B0, c0 = net['B0'], net['c0']
    jack = {v: np.zeros(N_BLOCKS) for v in METRICS}
    for b in range(N_BLOCKS):
        Psi_b = without_block(BT, cT, b).sum(0)
        dirs = directions(without_block(B0, c0, b), y)
        for v in METRICS:
            jack[v][b] = np.sum(Psi_b * dirs[v][1])
    dirs = directions(B0.sum(0) / c0.sum(), y)
    mean = T.mean(0)
    out = dict(n=len(T))
    for v in METRICS:
        A0, d = dirs[v]
        ct = np.sum(mean * d, axis=(1, 2))
        alpha = ct.sum()
        out[v] = dict(A0=A0, alpha=alpha, err=jackknife_error(jack[v]), per_term=ct, phi1=ct[2],
                      phi2=ct[[0, 1, 3, 4]].sum(),
                      z_diff=(net[v]['alpha10'] - alpha) / jackknife_error(net[v]['jack10'] - jack[v]))
    return out
