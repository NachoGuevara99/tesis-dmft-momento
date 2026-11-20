import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from common.data import load_mnist
from chapter5_phase_diagrams import model as mdl


def probe_steps(T_steps, count=30):
    """Log-spaced steps where the network is evaluated.

    Args:
        T_steps: number of training steps.
        count: approximate number of evaluations.
    Returns:
        set of steps, always including T_steps.
    """
    p = np.unique(np.round(np.logspace(0, np.log10(max(T_steps, 2)), count)).astype(int))
    return set(int(x) for x in p) | {T_steps}


def evaluate(model, X, y, Y1h, batch=2000):
    """Accuracy and mean squared error on a data set.

    Args:
        model: CenteredModel.
        X: inputs (n, D).
        y: integer labels (n,).
        Y1h: one-hot labels (n, classes).
        batch: evaluation batch size.
    Returns:
        accuracy, mean squared error.
    """
    model.eval()
    dtype = next(model.parameters()).dtype
    ok, sse, n = 0, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out = model(X[i:i + batch].to(dtype))
            ok += (out.argmax(1) == y[i:i + batch]).sum().item()
            diff = out - Y1h[i:i + batch].to(dtype)
            sse += float((diff ** 2).sum())
            n += diff.numel()
    model.train()
    return ok / len(X), sse / n


def train_point(eta0, gamma0, args, data, device):
    """Train one point (eta, gamma) of the diagram with mini-batch SGD with momentum.

    Args:
        eta0: learning rate eta.
        gamma0: richness parameter gamma.
        args: namespace with N, depth, nonlin, c, tau, dt, scheme, T_steps, batch_size, seed.
        data: (X_train, Y_train, X_test, y_test, Y_test, X_probe, K_task, order).
        device: torch device.
    Returns:
        dict with diverged, divergence_step, steps, cka, acc, loss_test, loss_batch
        (values at the probe steps) and acc_final, cka_final, loss_final.
    """
    X_tr, Y_tr, X_te, y_te, Y_te, X_probe, K_task, order = data
    torch.manual_seed(args.seed)
    model = mdl.CenteredModel(mdl.MLP, D=784, width=args.N, depth=args.depth, gamma0=gamma0,
                              nonlin=args.nonlin).to(device)
    if gamma0 < 1e-2:
        model = model.double()
    dtype = next(model.parameters()).dtype
    vel = [torch.zeros_like(p) for p in model.parameters()]
    if args.c > 0:
        for v in vel:
            v.normal_(0, np.sqrt(args.c))
    crit = nn.MSELoss()
    probes = probe_steps(args.T_steps)
    steps, cka_t, acc_t, loss_test, loss_batch = [], [], [], [], []
    diverged, div_step = False, None
    for t in range(args.T_steps):
        sl = order[args.batch_size * t: args.batch_size * (t + 1)].long()
        x, y = X_tr[sl].to(dtype), Y_tr[sl].to(dtype)
        for p in model.parameters():
            p.grad = None
        loss = crit(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p, v in zip(model.parameters(), vel):
                if p.grad is None:
                    continue
                if args.tau == 0:
                    p.sub_(eta0 * args.N * p.grad)
                else:
                    vn = v + (-v - eta0 * args.N * p.grad) / args.tau * args.dt
                    if args.scheme == 'explicit':
                        p.add_(v, alpha=args.dt)
                    elif args.scheme == 'semi_implicit':
                        p.add_(vn, alpha=args.dt)
                    else:
                        p.add_(v + vn, alpha=0.5 * args.dt)
                    v.copy_(vn)
        if not torch.isfinite(loss):
            diverged, div_step = True, t
            break
        if (t + 1) in probes:
            a, l = evaluate(model, X_te, y_te, Y_te)
            steps.append(t + 1)
            cka_t.append(mdl.cka_task(model, X_probe, K_task))
            acc_t.append(a)
            loss_test.append(l)
            loss_batch.append(float(loss.detach()))
    res = dict(diverged=diverged, divergence_step=div_step, steps=np.array(steps, dtype=np.int64),
               cka=np.array(cka_t), acc=np.array(acc_t), loss_test=np.array(loss_test),
               loss_batch=np.array(loss_batch))
    ok = bool(acc_t) and not diverged
    res['acc_final'] = float(acc_t[-1]) if ok else np.nan
    res['cka_final'] = float(cka_t[-1]) if ok else np.nan
    res['loss_final'] = float(loss_test[-1]) if ok else np.nan
    del model, vel
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def load_data(args, device):
    """Full MNIST on the device, the probe set and the stream of mini-batch indices.

    Args:
        args: namespace with mnist, probe_size, T_steps, batch_size, seed.
        device: torch device.
    Returns:
        (X_train, Y_train, X_test, y_test, Y_test, X_probe, K_task, order).
    """
    X_tr, y_tr, X_te, y_te = load_mnist(args.mnist)
    X_tr = torch.tensor(X_tr, dtype=torch.float32, device=device)
    Y_tr = torch.nn.functional.one_hot(torch.tensor(y_tr, device=device), 10).to(torch.float32)
    X_te = torch.tensor(X_te, dtype=torch.float32, device=device)
    y_te = torch.tensor(y_te, device=device)
    Y_te = torch.nn.functional.one_hot(y_te, 10).to(torch.float32)
    X_probe = X_te[:args.probe_size]
    K_task = mdl.task_kernel(torch.nn.functional.one_hot(y_te[:args.probe_size], 10))
    order = mdl.index_stream(len(X_tr), args.T_steps, args.batch_size, device, seed=args.seed)
    return X_tr, Y_tr, X_te, y_te, Y_te, X_probe, K_task, order


def save_npz(path, data):
    """Write an npz through a temporary file, so a failed write never leaves it broken.

    Args:
        path: output path.
        data: dict of arrays.
    """
    tmp = path[:-4] + '_writing.npz'
    np.savez_compressed(tmp, **{k: np.array(v, copy=True) for k, v in data.items()})
    os.replace(tmp, path)


def get_args():
    p = argparse.ArgumentParser(description='One phase diagram (or one chunk of its eta grid).')
    p.add_argument('--N', type=int, required=True, help='width')
    p.add_argument('--nonlin', type=str, default='tanh', choices=sorted(mdl.ACTIVATIONS))
    p.add_argument('--c', type=float, required=True, help='variance of the initial momenta')
    p.add_argument('--eta_exp', type=float, nargs=3, default=[-10, 10, 41],
                   metavar=('FROM', 'TO', 'COUNT'), help='log10 grid of eta')
    p.add_argument('--gamma_exp', type=float, nargs=3, default=[0, 10, 21],
                   metavar=('FROM', 'TO', 'COUNT'), help='log10 grid of gamma')
    p.add_argument('--chunk', type=int, default=0, help='chunk of the eta grid run by this job')
    p.add_argument('--n_chunks', type=int, default=1, help='number of chunks of the eta grid')
    p.add_argument('--tau', type=float, default=1.0)
    p.add_argument('--dt', type=float, default=1.0)
    p.add_argument('--scheme', type=str, default='midpoint',
                   choices=['explicit', 'semi_implicit', 'midpoint'])
    p.add_argument('--T_steps', type=int, default=100000)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--depth', type=int, default=3, help='depth of the network')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--probe_size', type=int, default=200)
    p.add_argument('--mnist', type=str, default=None, help='folder with the MNIST files')
    p.add_argument('--out', type=str, default='results/phase_diagram')
    return p.parse_args()


def main():
    args = get_args()
    etas_all = np.logspace(args.eta_exp[0], args.eta_exp[1], int(args.eta_exp[2]))[::-1]
    gammas = np.logspace(args.gamma_exp[0], args.gamma_exp[1], int(args.gamma_exp[2]))
    etas = np.array_split(etas_all, args.n_chunks)[args.chunk]
    label = 'N%d_%s_c%g_p%dof%d' % (args.N, args.nonlin, args.c, args.chunk, args.n_chunks)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'parameters_%s.json' % label), 'w') as f:
        json.dump(dict(vars(args), etas=etas.tolist(), gammas=gammas.tolist(),
                       device=str(device), torch=torch.__version__), f, indent=1)
    data = load_data(args, device)
    acc = np.full((len(etas), len(gammas)), np.nan)
    cka_f = np.full((len(etas), len(gammas)), np.nan)
    loss_f = np.full((len(etas), len(gammas)), np.nan)
    saved = {'etas': etas, 'gammas': gammas, 'etas_all': etas_all, 'chunk': np.array(args.chunk)}
    path = os.path.join(args.out, 'results_%s.npz' % label)
    for i, e0 in enumerate(etas):
        for j, g0 in enumerate(gammas):
            start = time.perf_counter()
            r = train_point(e0, g0, args, data, device)
            acc[i, j], cka_f[i, j], loss_f[i, j] = r['acc_final'], r['cka_final'], r['loss_final']
            for k in ('steps', 'cka', 'acc', 'loss_test', 'loss_batch'):
                saved['%s_%d_%d' % (k, i, j)] = r[k]
            print('  eta=%.2e gamma=%.2e acc=%.4f cka=%.4f loss=%.4e %.1f s%s'
                  % (e0, g0, acc[i, j], cka_f[i, j], loss_f[i, j], time.perf_counter() - start,
                     '  diverged at step %d' % r['divergence_step'] if r['diverged'] else ''), flush=True)
        saved.update(acc=acc, cka_final=cka_f, loss=loss_f)
        save_npz(path, saved)
    with open(os.path.join(args.out, 'table_%s.txt' % label), 'w') as f:
        f.write('# phase diagram %s, rows = etas, columns = gammas\n' % label)
        f.write('# gammas\n' + ' '.join('%.6g' % g for g in gammas) + '\n')
        f.write('# etas\n' + ' '.join('%.6g' % e for e in etas) + '\n')
        for name, M in (('acc', acc), ('cka_final', cka_f), ('loss_test', loss_f)):
            f.write('# %s\n' % name)
            for row in M:
                f.write(' '.join('%.6g' % v for v in row) + '\n')


if __name__ == '__main__':
    main()
