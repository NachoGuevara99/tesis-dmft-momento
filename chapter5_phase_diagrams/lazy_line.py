"""Sweep in the initial momentum c on the line eta = gamma^2 (Section 5.3), with the phase-diagram networks."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from chapter5_phase_diagrams import model as mdl
from chapter5_phase_diagrams.phase_diagram import load_data, save_npz, train_point


def line_points(gammas, c_exp, chunk, n_chunks):
    """Points (gamma, eta = gamma^2, c) of the line and the indices run by this chunk.

    Args:
        gammas: values of gamma.
        c_exp: (from, to, count) of the log10 grid of c; c = 0 is always added.
        chunk, n_chunks: this chunk and the number of chunks; the points are dealt in turn.
    Returns:
        values of c, list of points, indices of this chunk.
    """
    cs = np.concatenate([[0.0], np.logspace(c_exp[0], c_exp[1], int(c_exp[2]))])
    points = [(g, g ** 2, c) for g in gammas for c in cs]
    return cs, points, list(range(len(points)))[chunk::n_chunks]


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--N', type=int, required=True, help='width')
    p.add_argument('--nonlin', type=str, default='tanh', choices=sorted(mdl.ACTIVATIONS))
    p.add_argument('--gammas', type=float, nargs='+', default=[1e-3], help='values of gamma; eta = gamma^2')
    p.add_argument('--c_exp', type=float, nargs=3, default=[-4, 1, 6], metavar=('FROM', 'TO', 'COUNT'),
                   help='log10 grid of c; c = 0 is always added')
    p.add_argument('--chunk', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--tau', type=float, default=1.0)
    p.add_argument('--dt', type=float, default=0.1)
    p.add_argument('--scheme', type=str, default='midpoint', choices=['explicit', 'semi_implicit', 'midpoint'])
    p.add_argument('--T_steps', type=int, default=10000000)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--depth', type=int, default=3, help='depth of the network')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--probe_size', type=int, default=200)
    p.add_argument('--mnist', type=str, default=None, help='folder with the MNIST files')
    p.add_argument('--out', type=str, default='results/lazy_line')
    return p.parse_args()


def main():
    args = get_args()
    cs, points, mine = line_points(args.gammas, args.c_exp, args.chunk, args.n_chunks)
    label = 'N%d_%s_p%dof%d' % (args.N, args.nonlin, args.chunk, args.n_chunks)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'parameters_%s.json' % label), 'w') as f:
        json.dump(dict(vars(args), cs=cs.tolist(), points=[points[k] for k in mine], indices=mine,
                       device=str(device), torch=torch.__version__), f, indent=1)
    data = load_data(args, device)
    n = len(mine)
    final = {name: np.full(n, np.nan) for name in ('acc_final', 'cka_final', 'loss_final', 'loss_step1', 'seconds')}
    diverged = np.zeros(n, dtype=bool)
    div_step = np.full(n, -1, dtype=np.int64)
    saved = {'indices': np.array(mine, dtype=np.int64), 'gamma': np.array([points[k][0] for k in mine]),
             'eta': np.array([points[k][1] for k in mine]), 'c': np.array([points[k][2] for k in mine])}
    path = os.path.join(args.out, 'results_%s.npz' % label)
    for i, k in enumerate(mine):
        g0, e0, c0 = points[k]
        a = argparse.Namespace(**vars(args))
        a.c = c0
        start = time.perf_counter()
        r = train_point(e0, g0, a, data, device)
        final['seconds'][i] = time.perf_counter() - start
        for name in ('acc_final', 'cka_final', 'loss_final'):
            final[name][i] = r[name]
        if len(r['steps']) and r['steps'][0] == 1:
            final['loss_step1'][i] = r['loss_test'][0]
        diverged[i] = r['diverged']
        if r['diverged']:
            div_step[i] = r['divergence_step']
        for name in ('steps', 'acc', 'cka', 'loss_test', 'loss_batch'):
            saved['%s_%d' % (name, k)] = r[name]
        print('  [%3d] gamma=%.0e c=%.3e acc=%.4f cka=%.4f loss=%.4e %.1f s%s'
              % (k, g0, c0, final['acc_final'][i], final['cka_final'][i], final['loss_final'][i],
                 final['seconds'][i], '  diverged at step %d' % r['divergence_step'] if r['diverged'] else ''),
              flush=True)
        saved.update(final)
        saved.update(diverged=diverged, divergence_step=div_step)
        save_npz(path, saved)
    with open(os.path.join(args.out, 'table_%s.txt' % label), 'w') as f:
        f.write('# line eta = gamma^2, %s: N=%d tau=%g dt=%g scheme=%s T_steps=%d batch=%d depth=%d seed=%d\n'
                % (label, args.N, args.tau, args.dt, args.scheme, args.T_steps, args.batch_size, args.depth,
                   args.seed))
        f.write('# %4s %10s %10s %12s %8s %8s %12s %12s %4s %8s\n'
                % ('k', 'gamma', 'eta', 'c', 'acc', 'cka', 'L_final', 'L_step1', 'div', 'sec'))
        for i, k in enumerate(mine):
            f.write('%6d %10.3e %10.3e %12.5e %8.4f %8.4f %12.5e %12.5e %4d %8.1f\n'
                    % ((k,) + tuple(points[k]) + (final['acc_final'][i], final['cka_final'][i],
                                                  final['loss_final'][i], final['loss_step1'][i],
                                                  int(diverged[i]), final['seconds'][i])))


if __name__ == '__main__':
    main()
