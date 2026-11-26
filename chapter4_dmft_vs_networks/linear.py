"""Closed DMFT of deep linear networks for the linear runs of compare.py (Chapter 4)."""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dmft.linear import solve_dmft_linear
from dmft.output import loss


def rms_rel(a, b):
    """Relative RMS difference RMS(a - b) / RMS(b).

    Args:
        a, b: arrays of the same shape.
    Returns:
        float.
    """
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


def solve_case(Kx, y, par, tau, c, args):
    """Solve the closed system of one case and collect what is saved.

    Args:
        Kx, y: data kernel and labels of the network run.
        par: parameters.json of the network run.
        tau, c: momentum parameters.
        args: command-line arguments.
    Returns:
        loss (n_t,), convergence summary and a dict with the arrays to save.
    """
    dt = par['dt']['%g' % tau]
    label = 'tau%g_c%g' % (tau, c)
    start = time.perf_counter()
    sol = solve_dmft_linear(Kx, y, par['depth'], par['T'], dt, par['eta'], par['gamma'], tau, c,
                            num_iter=args.num_iter, alpha=args.alpha, tol=args.tol)
    seconds = time.perf_counter() - start
    L = np.asarray(loss(sol['R']))
    k = args.kernel_stride
    save = {'times_' + label: sol['times'], 'residual_' + label: sol['R'], 'loss_' + label: L,
            'history_' + label: np.asarray(sol['history']), 'changes_' + label: sol['changes'],
            'converged_' + label: np.array(sol['converged']), 'dt_' + label: np.array(dt)}
    for name, key in (('H', 'Phi'), ('G', 'G'), ('A', 'A'), ('B', 'B')):
        for l, K in enumerate(sol[key]):
            save['%s_%s_l%d' % (name, label, l)] = np.asarray(K)[::k, :, ::k, :]
    summary = dict(label=label, tau=tau, c=c, dt=dt, loss_T=float(L[-1]), iterations=len(sol['changes']),
                   last_change=float(sol['changes'][-1]), converged=bool(sol['converged']),
                   seconds=seconds)
    return L, summary, save


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True,
                   help='output folders of compare.py with --activation linear')
    p.add_argument('--num_iter', type=int, default=500, help='maximum number of iterations')
    p.add_argument('--alpha', type=float, default=0.3, help='fixed-point mixing')
    p.add_argument('--tol', type=float, default=1e-8, help='relative change at which the iteration stops')
    p.add_argument('--kernel_stride', type=int, default=5, help='save one of every k times of the kernels')
    return p.parse_args()


def main():
    args = get_args()
    all_converged = True
    for run in args.runs:
        with open(os.path.join(run, 'parameters.json')) as f:
            par = json.load(f)
        if par['activation'] != 'linear':
            raise SystemExit('%s is not a linear run (activation = %s)' % (run, par['activation']))
        problem = np.load(os.path.join(run, 'problem.npz'))
        Kx, y = np.asarray(problem['Kx']), np.asarray(problem['y'])
        out = os.path.join(run, 'closed')
        os.makedirs(out, exist_ok=True)
        net = np.load(os.path.join(run, 'comparison.npz'))
        saved, rows = dict(T=np.array(par['T']), kernel_stride=np.array(args.kernel_stride)), []
        for tau, c in par['cases']:
            L, row, save = solve_case(Kx, y, par, tau, c, args)
            saved.update(save)
            key = 'loss_net_%s_N%d' % (row['label'], max(par['widths']))
            if key in net.files and net[key].shape[1] == len(L):
                row['err_net'] = rms_rel(net[key].mean(0), L)
            rows.append(row)
            all_converged &= row['converged']
            print('%s: %d iterations, converged = %s, L(T) = %.6f'
                  % (row['label'], row['iterations'], row['converged'], row['loss_T']), flush=True)
        np.savez_compressed(os.path.join(out, 'closed.npz'), **saved)
        with open(os.path.join(out, 'table.txt'), 'w') as f:
            f.write('# closed linear DMFT; err_net = RMS(L_net - L_closed)/RMS(L_closed), '
                    'network averaged over seeds at the largest width\n')
            f.write('%-12s %-8s %-6s %-10s %-11s %-9s %s\n'
                    % ('case', 'dt', 'iter', 'converged', 'L(T)', 'err_net', 'last_change'))
            for r in rows:
                f.write('%-12s %-8g %-6d %-10s %-11.6f %-9s %.2e\n'
                        % (r['label'], r['dt'], r['iterations'], r['converged'], r['loss_T'],
                           '%.4f' % r['err_net'] if 'err_net' in r else '-', r['last_change']))
        with open(os.path.join(out, 'parameters.json'), 'w') as f:
            json.dump(dict(vars(args), run=run, cases=rows), f, indent=1)
    if not all_converged:
        sys.exit(2)


if __name__ == '__main__':
    main()
