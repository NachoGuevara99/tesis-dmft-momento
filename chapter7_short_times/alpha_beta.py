import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from chapter7_short_times import analysis as an

COLUMNS = ['dataset', 'beta', 'metric', 'n_seeds_theory', 'A0', 'alpha_theory', 'err_theory',
           'z_theory', 'term3', 'terms_1245', 'N_net', 'n_seeds_net', 't10', 'alpha_net_t10',
           'err_net_t10', 'alpha_net_t5', 'err_net_t5', 'z_net', 'z_diff', 'same_sign']


def read_parameters(folder):
    """Parameters of a run of psi_theory.py or measure_network.py.

    Args:
        folder: output folder.
    Returns:
        dict.
    """
    with open(os.path.join(folder, 'parameters.json'), encoding='utf-8') as f:
        return json.load(f)


def one_beta(theory_folder, network_folders):
    """Theoretical and measured alpha for one activation slope beta.

    Args:
        theory_folder: output of psi_theory.py.
        network_folders: outputs of measure_network.py with the same network (one tau and one c).
    Returns:
        parameters of the theory and of the networks, network_alignment and theory_alpha outputs.
    """
    pt = read_parameters(theory_folder)
    pn = read_parameters(network_folders[0])
    for k in ('dataset', 'n', 'data_seed', 'depth', 'nonlin', 'beta'):
        if pt[k] != pn[k]:
            raise RuntimeError('%s: theory and networks differ in %s' % (theory_folder, k))
    seeds, points, X, y, Kx = an.load_runs(network_folders)
    if len(points) != 1:
        raise RuntimeError('expected one (tau, c) per network folder')
    (tau, c), point = next(iter(points.items()))
    z = np.load(os.path.join(theory_folder, 'results.npz'))
    net = an.network_alignment(point, seeds, y, tau, c)
    th = an.theory_alpha(z['terms'], z['seeds'], net, z['y'], pt['N'] == pn['N'])
    return pt, pn, net, th


def get_args():
    p = argparse.ArgumentParser(description='Initial change of the alignment against beta, theory and networks.')
    p.add_argument('--theory', type=str, nargs='+', required=True,
                   help='outputs of psi_theory.py, one per beta')
    p.add_argument('--networks', type=str, nargs='+', required=True,
                   help='outputs of measure_network.py, in the same order as --theory; several '
                        'runs of the same beta joined with commas')
    p.add_argument('--out', type=str, default='results/alpha_beta')
    return p.parse_args()


def main():
    args = get_args()
    if len(args.theory) != len(args.networks):
        raise ValueError('--theory and --networks must have the same length')
    rows, saved = [], {}
    for th_dir, net_dirs in zip(args.theory, args.networks):
        pt, pn, net, th = one_beta(th_dir, net_dirs.split(','))
        d, b = pt['dataset'], float(pt['beta'])
        saved['%s_beta%g_t' % (d, b)] = net['t']
        for v in an.METRICS:
            q, w = th[v], net[v]
            rows.append([d, b, v, th['n'], q['A0'], q['alpha'], q['err'], q['alpha'] / q['err'], q['phi1'],
                         q['phi2'], pn['N'], net['n'], net['t'][net['k10']], w['alpha10'], w['err10'],
                         w['alpha5'], w['err5'], w['alpha10'] / w['err10'], q['z_diff'],
                         int(np.sign(w['alpha10']) == np.sign(q['alpha']))])
            for k in ('curve', 'curve_err', 'A', 'A_err'):
                saved['%s_%s_beta%g_%s' % (d, v, b, k)] = w[k]
            saved['%s_%s_beta%g_per_term' % (d, v, b)] = q['per_term']
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, 'results.npz'), **saved)
    with open(os.path.join(args.out, 'table.txt'), 'w', encoding='utf-8') as f:
        f.write('\t'.join(COLUMNS) + '\n')
        for r in sorted(rows, key=lambda r: (r[0], r[2], r[1])):
            f.write('\t'.join(x if isinstance(x, str) else '%d' % x if isinstance(x, (int, np.integer))
                              else '%g' % x if k in ('beta', 't10') else '%.6e' % x
                              for k, x in zip(COLUMNS, r)) + '\n')
    with open(os.path.join(args.out, 'parameters.json'), 'w') as f:
        json.dump(vars(args), f, indent=1)


if __name__ == '__main__':
    main()
