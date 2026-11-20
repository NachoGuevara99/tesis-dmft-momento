import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from jax import random

from common.data import build_problem
from common.network import init_network, train

SIGNS = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))


def saved_indices(n_rec, n_save):
    """Log-spaced record indices between 1 and n_rec - 1, without repetitions.

    Args:
        n_rec: number of recorded times, including t = 0.
        n_save: number of indices requested before removing repetitions.
    Returns:
        indices (at most n_save,).
    """
    return np.unique(np.round(np.logspace(0, np.log10(n_rec - 1), n_save)).astype(int))


def equal_time_kernel(field):
    """Equal-time kernel Phi_{mu nu}(t, t) = (1/N) sum_i field[i, t, mu] field[i, t, nu].

    Args:
        field: (N, n_t, n).
    Returns:
        (n_t, n, n).
    """
    return np.einsum('itm,itn->tmn', field, field) / field.shape[0]


def step_grid(tau, c_max, t_max_tau, steps_per_tau, dt_sqrtc, records):
    """Time step resolving both tau and the motion of the weights at speed sqrt(c).

    Args:
        tau: momentum time scale.
        c_max: largest c of the sweep.
        t_max_tau: the window ends at t = t_max_tau tau.
        steps_per_tau: dt <= tau / steps_per_tau.
        dt_sqrtc: dt <= dt_sqrtc / sqrt(c_max).
        records: number of recorded times after t = 0.
    Returns:
        dt, number of steps (a multiple of records), steps between records.
    """
    T = t_max_tau * tau
    dt_max = tau / steps_per_tau
    if c_max > 0:
        dt_max = min(dt_max, dt_sqrtc / np.sqrt(c_max))
    k = int(np.ceil(T / dt_max / records))
    return T / (k * records), k * records, k


def run_signs(X, y, args, params, momenta, tau, c, s_pi, s_wl, dt, T, save_every):
    """One training run with the signs (s_pi, s_wl) applied to P(0) and to W^L(0).

    Args:
        X, y: data.
        args: namespace with depth, N, eta, gamma, nonlin, beta.
        params, momenta: initialization from common.network.init_network.
        tau, c: momentum parameters.
        s_pi, s_wl: signs of the initial momenta and of the readout weights.
        dt, T: time step and total time.
        save_every: steps between records.
    Returns:
        times (n_t,), Phi^L(t, t) (n_t, n, n) or None if the run diverged.
    """
    L = args.depth
    mom = [s_pi * m for m in momenta]
    par = list(params)
    par[L] = s_wl * par[L]
    res = train(X, y, depth=L, N=args.N, T=T, dt=dt, eta=args.eta, gamma=args.gamma, tau=tau, c=c,
                activation=args.nonlin, beta=args.beta, scheme='midpoint', center=True,
                save_every=save_every, save_fields=True, init=(par, mom))
    if res['diverged']:
        return res['times'], None
    return res['times'], equal_time_kernel(res['phi'][L - 1])


def get_args():
    p = argparse.ArgumentParser(description='Change of the last hidden kernel at short times, '
                                            'with the antithetic quadruple (+-P(0)) x (+-W^L(0)).')
    p.add_argument('--dataset', type=str, required=True, choices=['mnist', 'cifar10'])
    p.add_argument('--n', type=int, default=10, help='number of data')
    p.add_argument('--data_seed', type=int, default=0)
    p.add_argument('--data_dir', type=str, default=None, help='folder with the dataset files')
    p.add_argument('--depth', type=int, default=3, help='number of hidden layers L')
    p.add_argument('--N', type=int, default=1000, help='width')
    p.add_argument('--nonlin', type=str, default='tanh')
    p.add_argument('--beta', type=float, default=0.8)
    p.add_argument('--cs', type=str, default='1', help='values of c, separated by spaces')
    p.add_argument('--taus', type=str, default='1', help='values of tau, separated by spaces')
    p.add_argument('--gamma', type=float, default=1e-3)
    p.add_argument('--eta', type=float, default=1e-6)
    p.add_argument('--seeds', type=int, default=64, help='number of initializations')
    p.add_argument('--seed0', type=int, default=0, help='first initialization seed')
    p.add_argument('--t_max_tau', type=float, default=4.0, help='window up to t = t_max_tau tau')
    p.add_argument('--steps_per_tau', type=int, default=200)
    p.add_argument('--dt_sqrtc', type=float, default=0.02)
    p.add_argument('--records', type=int, default=400, help='recorded times after t = 0')
    p.add_argument('--n_save', type=int, default=70, help='log-spaced times that are saved')
    p.add_argument('--dt_check', type=int, default=2, help='seeds repeated with dt/2')
    p.add_argument('--out', type=str, default='results/short_times')
    return p.parse_args()


def main():
    args = get_args()
    cs = [float(s) for s in args.cs.split()]
    taus = [float(s) for s in args.taus.split()]
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    os.makedirs(args.out, exist_ok=True)
    X, y, Kx = build_problem(args.dataset, n=args.n, seed=args.data_seed, folder=args.data_dir)
    D, n = X.shape
    grid = {tau: step_grid(tau, max(cs), args.t_max_tau, args.steps_per_tau, args.dt_sqrtc, args.records)
            for tau in taus}
    idx = saved_indices(args.records + 1, args.n_save)
    n_chk = min(args.dt_check, len(seeds))
    out = dict(cs=np.array(cs), taus=np.array(taus), seeds=np.array(seeds), signs=np.array(SIGNS),
               idx=idx, X=np.asarray(X), y=np.asarray(y), Kx=np.asarray(Kx))
    diverged = []
    for it, tau in enumerate(taus):
        dt, steps, k_rec = grid[tau]
        T = steps * dt
        for ic, c in enumerate(cs):
            dPhi = np.full((len(seeds), 4, len(idx), n, n), np.nan, dtype=np.float32)
            Phi0 = np.zeros((len(seeds), n, n))
            chk = np.full((n_chk, len(idx)), np.nan)
            times = None
            for js, s in enumerate(seeds):
                params, momenta = init_network(args.depth, args.N, D, c, random.PRNGKey(s))
                for k, (s_pi, s_wl) in enumerate(SIGNS):
                    tt, Phi = run_signs(X, y, args, params, momenta, tau, c, s_pi, s_wl, dt, T, k_rec)
                    if Phi is None:
                        diverged.append((tau, c, s, k))
                        continue
                    if k == 0:
                        Phi0[js] = Phi[0]
                    elif np.linalg.norm(Phi[0] - Phi0[js]) / np.linalg.norm(Phi0[js]) > 1e-10:
                        raise RuntimeError('Phi(0, 0) changes with the signs')
                    dPhi[js, k] = (Phi[idx] - Phi[0]).astype(np.float32)
                    times = tt[idx]
                if js < n_chk:
                    _, Phi_f = run_signs(X, y, args, params, momenta, tau, c, 1.0, 1.0, dt / 2, T, 2 * k_rec)
                    if Phi_f is not None and not np.isnan(dPhi[js, 0]).any():
                        fine = Phi_f[idx] - Phi_f[0]
                        coarse = dPhi[js, 0].astype(np.float64)
                        chk[js] = np.linalg.norm(coarse - fine, axis=(1, 2)) / np.linalg.norm(fine, axis=(1, 2))
            suffix = 'c%d_tau%d' % (ic, it)
            out['dPhi_' + suffix] = dPhi
            out['Phi0_' + suffix] = Phi0
            out['dt_check_' + suffix] = chk
            if times is not None:
                out['t_tau%d' % it] = times
            print('  tau=%g c=%g done' % (tau, c), flush=True)
    np.savez_compressed(os.path.join(args.out, 'results.npz'), **out)
    with open(os.path.join(args.out, 'parameters.json'), 'w') as f:
        json.dump(dict(vars(args), diverged=diverged,
                       grid={'%g' % t: dict(dt=v[0], steps=v[1], record_every=v[2]) for t, v in grid.items()}),
                  f, indent=1)


if __name__ == '__main__':
    main()
