"""DMFT with momentum against networks with the same parameters, time step and scheme (Chapter 4)."""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import jax.numpy as jnp

from common.activations import get_activation
from common.data import build_problem, save_problem
from common.network import empirical_kernel, kernel_alignment, train
from dmft.output import loss
from dmft.solver import hidden_layers, solve_dmft


def data_kernel_jax(X):
    """Data kernel K^x = X^T X / D computed with JAX, as in the runs of the thesis.

    Args:
        X: inputs (D, n).
    Returns:
        K^x (n, n), as a JAX array.
    """
    X = jnp.asarray(X)
    return X.T @ X / X.shape[0]


def time_step(tau, dt_max, dt_over_tau):
    """Integration step of a case, dt = min(tau / dt_over_tau, dt_max).

    Args:
        tau: momentum time scale.
        dt_max: largest step.
        dt_over_tau: minimum number of steps per tau.
    Returns:
        dt.
    """
    return dt_max if tau <= 0 else min(tau / dt_over_tau, dt_max)


def cases_of(taus, cs):
    """Cases (tau, c), without tau = 0 and c > 0, where c does not act.

    Args:
        taus, cs: values of tau and c.
    Returns:
        list of (tau, c).
    """
    return [(tau, c) for tau in taus for c in cs if not (tau == 0 and c > 0)]


def stride(K, k):
    """One of every k times of a two-time kernel, in t and in s.

    Args:
        K: kernel (n_t, n, n_t, n).
        k: stride.
    Returns:
        (n_t / k, n, n_t / k, n).
    """
    return np.asarray(K)[::k, :, ::k, :]


def run_theory(Kx, y, args, eta, tau, c, dt, keep_kernels, label):
    """Solve the DMFT of one case and collect what is saved.

    Args:
        Kx, y: data kernel and labels.
        args: command-line arguments.
        eta: learning rate.
        tau, c: momentum parameters.
        dt: time step.
        keep_kernels: also save Phi, G, A, B.
        label: case label, tau<tau>_c<c>.
    Returns:
        loss (n_t,), Phi and G of the hidden layers, fixed-point oscillation, and a dict
        with the arrays to save.
    """
    phi, dphi, ddphi = get_activation(args.activation, args.beta)
    res = solve_dmft(Kx, y, depth=args.depth, T=args.T, dt=dt, eta=eta, gamma=args.gamma, tau=tau,
                     c=c, phi=phi, dphi=dphi, ddphi=ddphi, samples=args.samples,
                     num_iter=args.num_iter, alpha=args.alpha, batch_size=args.batch_size, seed=0)
    L = np.asarray(loss(res['R']))
    history = np.array([h[-1] for h in res['history']])
    osc = float(np.std(history[-5:]) / (abs(np.mean(history[-5:])) + 1e-30))
    Phi = hidden_layers(res['Phi'], 'Phi')
    G = hidden_layers(res['G'], 'G')
    save = {'loss_dmft_' + label: L, 'oscillation_' + label: np.array(osc),
            'history_' + label: history, 'residual_dmft_' + label: np.asarray(res['R'])}
    if keep_kernels:
        for l in range(args.depth):
            save['Phi_dmft_%s_l%d' % (label, l + 1)] = stride(Phi[l], args.kernel_stride)
            save['G_dmft_%s_l%d' % (label, l + 1)] = stride(G[l], args.kernel_stride)
        for l, A in enumerate(res['A']):
            save['A_dmft_%s_l%d' % (label, l)] = stride(A, args.kernel_stride)
        for l, B in enumerate(res['B']):
            save['B_dmft_%s_l%d' % (label, l)] = stride(B, args.kernel_stride)
    for l, h in enumerate(res['h_edges']):
        if h is not None:
            save['h_dmft_%s_l%d' % (label, l + 1)] = h
    return L, Phi, G, osc, save


def run_networks(X, y, args, eta, tau, c, dt, n_t, Phi_th, G_th, N, keep_kernels, label):
    """Train the networks of one width for every seed.

    Args:
        X, y: inputs and labels.
        args: command-line arguments.
        eta: learning rate.
        tau, c: momentum parameters.
        dt: time step.
        n_t: number of times of the theory, 0 to T - dt.
        Phi_th, G_th: theory kernels of the hidden layers, or None without theory.
        N: width.
        keep_kernels: save the kernels of the first seed.
        label: case label, tau<tau>_c<c>.
    Returns:
        losses (seeds, n_t), alignments of Phi and G (seeds, L) or None, and a dict with
        the arrays to save.
    """
    losses, a_Phi, a_G, save = [], [], [], {}
    for s in args.seeds:
        out = train(X, y, depth=args.depth, N=N, T=args.T, dt=dt, eta=eta, gamma=args.gamma,
                    tau=tau, c=c, activation=args.activation, beta=args.beta, scheme=args.scheme,
                    seed=s, center=True, save_every=1, save_fields=True)
        if out['diverged']:
            print('  N=%d seed %d diverged at step %s' % (N, s, out['divergence_step']), flush=True)
            continue
        losses.append(np.asarray(out['loss'])[:n_t])
        keep = keep_kernels and s == args.seeds[0]
        if Phi_th is not None or keep:
            Phi_net = [empirical_kernel(out['phi'][l][:, :n_t, :]) for l in range(args.depth)]
            G_net = [empirical_kernel(out['g'][l][:, :n_t, :]) for l in range(args.depth)]
        if Phi_th is not None:
            a_Phi.append([kernel_alignment(Phi_th[l], Phi_net[l]) for l in range(args.depth)])
            a_G.append([kernel_alignment(G_th[l], G_net[l]) for l in range(args.depth)])
        for l in range(args.depth):
            h = np.asarray(out['h'][l])
            save['h_net_%s_N%d_s%d_l%d' % (label, N, s, l + 1)] = np.stack(
                [h[:, 0, :], h[:, n_t - 1, :]], axis=-1)
        if keep:
            for l in range(args.depth):
                save['Phi_net_%s_N%d_s%d_l%d' % (label, N, s, l + 1)] = stride(Phi_net[l], args.kernel_stride)
                save['G_net_%s_N%d_s%d_l%d' % (label, N, s, l + 1)] = stride(G_net[l], args.kernel_stride)
    if Phi_th is None:
        return np.array(losses), None, None, save
    return np.array(losses), np.array(a_Phi), np.array(a_G), save


def relative_errors(L_net, L_th):
    """Relative RMS differences between the network and theory losses.

    Args:
        L_net: network losses (seeds, n_t).
        L_th: theory loss (n_t,).
    Returns:
        err_ind (seeds,), err_mean.
    """
    norm = np.mean(L_th ** 2)
    err_ind = np.sqrt(np.mean((L_net - L_th[None]) ** 2, axis=1) / norm)
    err_mean = np.sqrt(np.mean((L_net.mean(0) - L_th) ** 2) / norm)
    return err_ind, err_mean


def write_table(path, rows, args, eta):
    """Readable summary, one row per case and width.

    Args:
        path: output file.
        rows: list of row tuples.
        args: command-line arguments.
        eta: learning rate.
    """
    with open(path, 'w') as f:
        f.write('# DMFT with momentum against networks: dataset = %s, n = %d, depth = %d, '
                'activation = %s, beta = %g, gamma = %g, eta = %g, T = %g, scheme = %s\n'
                % (args.dataset, args.n, args.depth, args.activation, args.beta, args.gamma, eta,
                   args.T, args.scheme))
        if args.no_dmft:
            f.write('# networks only; L(T) is the loss at t = T - dt, mean and spread over seeds\n')
            f.write('%-6s %-6s %-7s %-12s %-12s %s\n' % ('tau', 'c', 'N', 'L(T)', 'spread', 'n_ok'))
            for tau, c, N, m, s, k in rows:
                f.write('%-6g %-6g %-7d %-12.6g %-12.6g %d\n' % (tau, c, N, m, s, k))
            return
        f.write('# solver: samples = %d, num_iter = %d, alpha = %g; seeds = %s\n'
                % (args.samples, args.num_iter, args.alpha, args.seeds))
        f.write('# err_ind per seed (mean, spread), err_mean after averaging the seeds, '
                'A = cosine theory-network per layer, osc = fixed-point oscillation\n')
        f.write('%-6s %-6s %-7s %-11s %-9s %-11s %-8s %-28s %s\n'
                % ('tau', 'c', 'N', 'err_ind', 'spread', 'err_mean', 'osc', 'A(Phi)', 'A(G)'))
        for tau, c, N, ei, es, em, osc, ap, ag in rows:
            f.write('%-6g %-6g %-7d %-11.5f %-9.5f %-11.5f %-8.4f %-28s %s\n'
                    % (tau, c, N, ei, es, em, osc, np.array2string(ap, precision=4),
                       np.array2string(ag, precision=4)))


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'mnist'])
    p.add_argument('--n', type=int, default=10, help='number of data')
    p.add_argument('--class_a', type=int, default=0)
    p.add_argument('--class_b', type=int, default=1)
    p.add_argument('--data_dir', type=str, default=None, help='folder with the dataset files')
    p.add_argument('--depth', type=int, default=3, help='number of hidden layers L')
    p.add_argument('--activation', type=str, default='tanh')
    p.add_argument('--beta', type=float, default=0.8)
    p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--eta', type=float, default=None, help='learning rate, gamma^2 by default')
    p.add_argument('--T', type=float, default=10.0, help='total training time')
    p.add_argument('--dt_max', type=float, default=0.1)
    p.add_argument('--dt_over_tau', type=float, default=10.0)
    p.add_argument('--taus', type=float, nargs='+', default=[0.0, 1.0])
    p.add_argument('--cs', type=float, nargs='+', default=[0.0, 1.0])
    p.add_argument('--widths', type=int, nargs='+',
                   default=[2, 5, 10, 25, 50, 100, 250, 500, 1000, 2000, 4000, 8000])
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--scheme', type=str, default='explicit',
                   choices=['explicit', 'semi_implicit', 'midpoint'],
                   help='explicit, the same scheme as the DMFT solver')
    p.add_argument('--samples', type=int, default=1000, help='samples of the effective neuron')
    p.add_argument('--num_iter', type=int, default=50, help='fixed-point iterations')
    p.add_argument('--alpha', type=float, default=0.15, help='fixed-point mixing')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--kernels', type=str, default='figure', choices=['figure', 'all', 'none'],
                   help='cases whose kernels are saved: the figure case, all, or none')
    p.add_argument('--figure_case', type=float, nargs=2, default=[1.0, 1.0], metavar=('TAU', 'C'))
    p.add_argument('--N_figure', type=int, default=None, help='width of the saved network kernels, '
                   'the largest by default')
    p.add_argument('--kernel_stride', type=int, default=1, help='save one of every k times of the kernels')
    p.add_argument('--no_dmft', action='store_true', help='train only the networks')
    p.add_argument('--out', type=str, default='results/dmft_vs_networks')
    return p.parse_args()


def main():
    args = get_args()
    eta = args.eta if args.eta is not None else args.gamma ** 2
    N_fig = args.N_figure if args.N_figure is not None else max(args.widths)
    os.makedirs(args.out, exist_ok=True)
    X, y, _ = build_problem(args.dataset, n=args.n, class_a=args.class_a, class_b=args.class_b,
                            folder=args.data_dir)
    Kx = data_kernel_jax(X)
    save_problem(args.out, X, y, Kx, meta=dict(dataset=args.dataset, n=args.n, class_a=args.class_a,
                                               class_b=args.class_b))
    cases = cases_of(args.taus, args.cs)
    saved = dict(T=np.array(args.T), widths=np.array(args.widths),
                 kernel_stride=np.array(args.kernel_stride))
    rows = []
    for tau, c in cases:
        dt = time_step(tau, args.dt_max, args.dt_over_tau)
        n_t = int(round(args.T / dt))
        label = 'tau%g_c%g' % (tau, c)
        is_figure = (tau, c) == tuple(args.figure_case)
        keep = args.kernels == 'all' or (args.kernels == 'figure' and is_figure)
        print('tau = %g, c = %g, dt = %g, n_t = %d' % (tau, c, dt, n_t), flush=True)
        L_th, Phi_th, G_th, osc = None, None, None, float('nan')
        if not args.no_dmft:
            start = time.perf_counter()
            L_th, Phi_th, G_th, osc, save = run_theory(Kx, y, args, eta, tau, c, dt, keep, label)
            saved.update(save)
            print('  DMFT: %.0f s, L(T) = %.6f, oscillation = %.4f'
                  % (time.perf_counter() - start, L_th[-1], osc), flush=True)
        for N in args.widths:
            L_net, a_Phi, a_G, save = run_networks(X, y, args, eta, tau, c, dt, n_t, Phi_th, G_th, N,
                                                   keep and N == N_fig, label)
            saved.update(save)
            if len(L_net) == 0:
                continue
            saved['loss_net_%s_N%d' % (label, N)] = L_net
            if L_th is None:
                rows.append((tau, c, N, L_net[:, -1].mean(), L_net[:, -1].std(), len(L_net)))
                print('  N = %d: L(T) = %.6f' % (N, L_net[:, -1].mean()), flush=True)
                continue
            err_ind, err_mean = relative_errors(L_net, L_th)
            saved['align_Phi_%s_N%d' % (label, N)] = a_Phi
            saved['align_G_%s_N%d' % (label, N)] = a_G
            rows.append((tau, c, N, err_ind.mean(), err_ind.std(), err_mean, osc, a_Phi.mean(0),
                         a_G.mean(0)))
            print('  N = %d: err_ind = %.5f, err_mean = %.5f' % (N, err_ind.mean(), err_mean), flush=True)
    np.savez_compressed(os.path.join(args.out, 'comparison.npz'), **saved)
    write_table(os.path.join(args.out, 'table.txt'), rows, args, eta)
    with open(os.path.join(args.out, 'parameters.json'), 'w') as f:
        json.dump(dict(vars(args), eta=eta, cases=cases,
                       dt={'%g' % tau: time_step(tau, args.dt_max, args.dt_over_tau) for tau in args.taus}),
                  f, indent=1)


if __name__ == '__main__':
    main()
