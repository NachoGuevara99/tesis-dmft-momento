"""Figures of Chapter 4 and Appendix C, one subcommand per figure."""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib
import matplotlib.pyplot as plt

from common.plot_style import (BOTTOM, KERNEL_CMAP, LAYER_COLORS, LEFT_MAP, RIGHT, ROW_GAP, TOP,
                               curve_axes, save)

PANEL_FIG1 = (2.0, 1.5)
PANEL = (2.87, 1.75)
GRAY = '0.6'
SEED = 0
SYMBOL = {'Phi': r'\Phi', 'G': 'G'}


def label(tau, c):
    """Case label tau<tau>_c<c>.

    Args:
        tau, c: momentum parameters.
    Returns:
        str.
    """
    return 'tau%g_c%g' % (tau, c)


def case_key(lab):
    """(tau, c) of a case label, for sorting.

    Args:
        lab: label tau<tau>_c<c>.
    Returns:
        (tau, c).
    """
    m = re.match(r'tau([\d.]+)_c([\d.]+)', lab)
    return (float(m.group(1)), float(m.group(2))) if m else (9e9, 9e9)


def read_run(folder):
    """Results and parameters of a run of compare.py.

    Args:
        folder: output folder of compare.py.
    Returns:
        npz of comparison.npz, dict of parameters.json.
    """
    with open(os.path.join(folder, 'parameters.json')) as f:
        par = json.load(f)
    return np.load(os.path.join(folder, 'comparison.npz'), allow_pickle=True), par


def times(L, T):
    """Times of a curve of length n_t on [0, T).

    Args:
        L: curve (n_t,).
        T: total time.
    Returns:
        t (n_t,).
    """
    return np.arange(len(L)) * (T / len(L))


def inventory(d):
    """Figure case, depth, width and seed of the saved network kernels, cases and widths.

    Args:
        d: npz of comparison.npz.
    Returns:
        dict with case, depth, N_fig, seed_fig, cases, widths, n_t, n.
    """
    inv = {}
    cases = sorted({re.match(r'Phi_dmft_(.+)_l1$', k).group(1) for k in d.files
                    if re.match(r'Phi_dmft_(.+)_l1$', k)})
    if not cases:
        raise SystemExit('comparison.npz has no saved kernels (run with --kernels all or figure)')
    inv['case'] = cases[0]
    inv['depth'] = len([k for k in d.files if re.match(r'Phi_dmft_%s_l\d+$' % inv['case'], k)])
    m = [re.match(r'Phi_net_%s_N(\d+)_s(\d+)_l1$' % inv['case'], k) for k in d.files]
    m = [x for x in m if x]
    inv['N_fig'], inv['seed_fig'] = int(m[0].group(1)), int(m[0].group(2))
    inv['cases'] = sorted({k[len('loss_dmft_'):] for k in d.files if k.startswith('loss_dmft_')}, key=case_key)
    inv['widths'] = sorted({int(re.match(r'align_Phi_%s_N(\d+)$' % inv['case'], k).group(1))
                            for k in d.files if re.match(r'align_Phi_%s_N\d+$' % inv['case'], k)})
    K = d['Phi_dmft_%s_l1' % inv['case']]
    inv['n_t'], inv['n'] = K.shape[0], K.shape[1]
    return inv


def density(x, n=400):
    """Gaussian kernel density estimate with Scott's bandwidth.

    Args:
        x: samples.
        n: number of evaluation points.
    Returns:
        grid (n,), density (n,).
    """
    from scipy.stats import gaussian_kde
    x = np.asarray(x, dtype=float).ravel()
    xs = np.linspace(x.min(), x.max(), n)
    return xs, gaussian_kde(x)(xs)


def panel_loss(ax, d, inv, T):
    """Panel (a): loss of one network of the largest width and of the DMFT.

    Args:
        ax: axes.
        d: npz of comparison.npz.
        inv: output of inventory.
        T: total time.
    """
    N = inv['widths'][-1]
    for col, lab in zip(LAYER_COLORS, inv['cases']):
        L_th = d['loss_dmft_%s' % lab]
        t = times(L_th, T)
        k = 'loss_net_%s_N%d' % (lab, N)
        if k in d.files:
            ax.plot(t, d[k][inv['seed_fig']], '-', color=col, label=r'red, $N = %d$' % N)
        ax.plot(t, L_th, '--', color='k', label='DMFT')
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$\mathcal{L}$')
    ax.legend(loc='upper right')


def panel_density(ax, d, inv, which):
    """Panels (b) and (c): density of the preactivations of each layer at t = 0 or t = T.

    Args:
        ax: axes.
        d: npz of comparison.npz.
        inv: output of inventory.
        which: 0 for t = 0, 1 for t = T.
    """
    for l in range(inv['depth']):
        col = LAYER_COLORS[l % len(LAYER_COLORS)]
        k = 'h_net_%s_N%d_s%d_l%d' % (inv['case'], inv['N_fig'], inv['seed_fig'], l + 1)
        if k in d.files:
            x, y = density(d[k][..., which])
            ax.plot(x, y, '-', color=col, label=r'$\ell = %d$' % (l + 1))
        x, y = density(d['h_dmft_%s_l%d' % (inv['case'], l + 1)][..., which])
        ax.plot(x, y, '--', color='k', lw=0.8)
    ax.set_xlabel(r'$h$')
    ax.set_ylabel('densidad inicial' if which == 0 else 'densidad final')
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    ax.legend(loc='upper right')


def kernel_maps(fig, d, inv, name, mode):
    """Panels (d), (e), (g), (h): network (top) and DMFT (bottom) kernels, one column per layer.

    Args:
        fig: figure.
        d: npz of comparison.npz.
        inv: output of inventory.
        name: 'Phi' or 'G'.
        mode: 'final', the n x n kernel at t = s = T; 'dynamics', the trace over data in (t, s).
    """
    n_t = inv['n_t']
    sym = SYMBOL[name]
    rot = r'$%s^{\ell}_{\mu\nu}$' % sym if mode == 'final' else r'$%s^{\ell}(t,s)$' % sym
    W, H = fig.get_size_inches()
    n = inv['depth']
    q = (H - TOP - BOTTOM - ROW_GAP) / 2
    col_gap = (W - LEFT_MAP - RIGHT - n * q) / (n - 1)
    axs = [[fig.add_axes([(LEFT_MAP + j * (q + col_gap)) / W, (BOTTOM + (1 - i) * (q + ROW_GAP)) / H,
                          q / W, q / H]) for j in range(n)] for i in range(2)]
    for l in range(inv['depth']):
        k_net = '%s_net_%s_N%d_s%d_l%d' % (name, inv['case'], inv['N_fig'], inv['seed_fig'], l + 1)
        k_th = '%s_dmft_%s_l%d' % (name, inv['case'], l + 1)
        M = {}
        for row, key in ((0, k_net), (1, k_th)):
            if key not in d.files:
                continue
            K = d[key]
            M[row] = K[n_t - 1, :, n_t - 1, :] if mode == 'final' else np.einsum('tmsm->ts', K)
        if not M:
            for row in (0, 1):
                axs[row][l].axis('off')
            continue
        lo = min(x.min() for x in M.values())
        hi = max(x.max() for x in M.values())
        for row, who in ((0, 'red'), (1, 'DMFT')):
            ax = axs[row][l]
            if row not in M:
                ax.axis('off')
                continue
            ax.imshow(M[row], cmap=KERNEL_CMAP, vmin=lo, vmax=hi,
                      origin='upper' if mode == 'final' else 'lower')
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(r'$\ell = %d$' % (l + 1), fontsize=6, pad=2)
            if l == 0:
                ax.set_ylabel('%s %s' % (who, rot), fontsize=6)


def panel_alignment(ax, d, inv, name):
    """Panels (f) and (i): cosine between the DMFT and network kernels against the width.

    Args:
        ax: axes.
        d: npz of comparison.npz.
        inv: output of inventory.
        name: 'Phi' or 'G'.
    """
    for l in range(inv['depth']):
        m, s = [], []
        for N in inv['widths']:
            A = d['align_%s_%s_N%d' % (name, inv['case'], N)]
            m.append(A[:, l].mean())
            s.append(A[:, l].std())
        ax.errorbar(inv['widths'], m, yerr=s, marker='o', ms=2, lw=0.8, elinewidth=0.6, capsize=0,
                    color=LAYER_COLORS[l % len(LAYER_COLORS)], label=r'$\ell = %d$' % (l + 1))
    ax.set_xscale('log')
    ax.set_xlabel(r'$N$')
    sym = SYMBOL[name]
    ax.set_ylabel(r'$\mathcal{A}(%s^{\ell}_{DMFT}, %s^{\ell}_{NN})$' % (sym, sym))
    ax.legend(loc='lower right')


def figure1(run, out):
    """Nine panels of Figs. 4.1 to 4.3 and C.1 to C.3 for one run.

    Args:
        run: output folder of compare.py with the kernels of the case.
        out: output folder.
    """
    d, par = read_run(run)
    inv = inventory(d)
    T = float(par['T'])
    curves = [('a_perdida', lambda ax: panel_loss(ax, d, inv, T)),
              ('b_densidad_inicial', lambda ax: panel_density(ax, d, inv, 0)),
              ('c_densidad_final', lambda ax: panel_density(ax, d, inv, 1)),
              ('f_convergencia_Phi', lambda ax: panel_alignment(ax, d, inv, 'Phi')),
              ('i_convergencia_G', lambda ax: panel_alignment(ax, d, inv, 'G'))]
    for name, draw in curves:
        f = plt.figure(figsize=PANEL_FIG1)
        draw(curve_axes(f))
        save(f, os.path.join(out, name + '.png'), dpi=300)
        plt.close(f)
    for name, which, mode in (('d_Phi_final', 'Phi', 'final'), ('e_Phi_dinamica', 'Phi', 'dynamics'),
                              ('g_G_final', 'G', 'final'), ('h_G_dinamica', 'G', 'dynamics')):
        f = plt.figure(figsize=PANEL_FIG1)
        kernel_maps(f, d, inv, which, mode)
        save(f, os.path.join(out, name + '.png'), dpi=300)
        plt.close(f)


def network_and_theory(root, c_only=None):
    """{(tau, c): (t, L_net, L_dmft, N)} for the runs of a root, one network of the largest width.

    Args:
        root: folder with one run of compare.py per case.
        c_only: keep only this value of c.
    Returns:
        dict.
    """
    out = {}
    for path in sorted(glob.glob(os.path.join(root, '*', 'comparison.npz'))):
        d, par = read_run(os.path.dirname(path))
        lab = [k[len('loss_dmft_'):] for k in d.files if k.startswith('loss_dmft_')][0]
        tau, c = case_key(lab)
        if c_only is not None and c != c_only:
            continue
        N = int(np.max(par['widths']))
        L_th = d['loss_dmft_%s' % lab]
        out[(tau, c)] = (times(L_th, float(par['T'])), d['loss_net_%s_N%d' % (lab, N)][SEED], L_th, N)
    return out


def tau_figures(rich, lazy, out):
    """Fig. 4.4: loss for tau = 0, 1, 2, 5 with c = 0, for gamma = 1 and gamma = 0.001, and L(T) against tau.

    Args:
        rich, lazy: roots of the runs with gamma = 1 and gamma = 0.001.
        out: output folder.
    """
    data = {1.0: network_and_theory(rich, 0.0), 0.001: network_and_theory(lazy, 0.0)}
    taus = sorted(set().union(*[set(k[0] for k in v) for v in data.values()]))
    cols = plt.get_cmap('viridis')(np.linspace(0, 0.85, len(taus)))
    color = {tau: (GRAY if tau == 0 else col) for col, tau in zip(cols, taus)}
    ylim = (-0.03, 1.05)
    for g, name in ((1.0, 'perdida_tau_c0_g1.png'), (0.001, 'perdida_tau_c0_g0.001.png')):
        f = plt.figure(figsize=PANEL)
        ax = curve_axes(f)
        for (tau, c) in sorted(data[g]):
            t, L_net, L_th, N = data[g][(tau, c)]
            ax.plot(t, L_net, '-', color=color[tau], label=r'$\tau = %g$' % tau)
            ax.plot(t, L_th, '--', color='k', lw=0.8)
        ax.plot([], [], 'k-', label=r'red, $N = %d$' % N)
        ax.plot([], [], 'k--', lw=0.8, label='DMFT')
        ax.set_ylim(*ylim)
        ax.set_xlabel(r'$t$')
        ax.set_ylabel(r'$\mathcal{L}$')
        ax.legend(loc='lower left')
        save(f, os.path.join(out, name), dpi=300)
        plt.close(f)
    f = plt.figure(figsize=PANEL)
    ax = curve_axes(f)
    for g, col in ((1.0, 'tab:blue'), (0.001, 'tab:red')):
        keys = sorted(data[g])
        ts = [k[0] for k in keys]
        ax.plot(ts, [data[g][k][1][-1] for k in keys], 'o-', color=col, ms=3, label=r'$\gamma = %g$' % g)
        ax.plot(ts, [data[g][k][2][-1] for k in keys], 'x--', color='k', ms=4, lw=0.8)
    N = data[1.0][min(data[1.0])][3]
    ax.plot([], [], 'o', color='0.5', ms=3, label=r'red, $N = %d$' % N)
    ax.plot([], [], 'x', color='k', ms=4, label='DMFT')
    ax.set_ylim(*ylim)
    ax.set_xlabel(r'$\tau$')
    ax.set_ylabel(r'$\mathcal{L}(T)$')
    ax.legend(loc='lower right')
    save(f, os.path.join(out, 'perdida_final_tau.png'), dpi=300)
    plt.close(f)


def momentum_figures(root, out):
    """Fig. 4.5: loss for c = 0, 1, 5 at each tau, with gradient flow as reference.

    Args:
        root: root of the runs with gamma = 1, one folder per case.
        out: output folder.
    """
    data = network_and_theory(root)
    N = max(v[3] for v in data.values())
    for tau in sorted({k[0] for k in data if k[0] > 0}):
        cs = sorted({k[1] for k in data if k[0] == tau})
        cols = plt.get_cmap('plasma')(np.linspace(0, 0.75, len(cs)))
        f = plt.figure(figsize=PANEL)
        ax = curve_axes(f)
        for key, col, lab in [((0.0, 0.0), GRAY, r'$\tau = 0$')] + [((tau, c), cl, r'$c = %g$' % c)
                                                                   for cl, c in zip(cols, cs)]:
            t, L_net, L_th, _ = data[key]
            ax.plot(t, L_net, '-', color=col, label=lab)
            ax.plot(t, L_th, '--', color='k', lw=0.8)
        ax.set_xlabel(r'$t$')
        ax.set_ylabel(r'$\mathcal{L}$')
        ax.plot([], [], 'k-', label=r'red, $N = %d$' % N)
        ax.plot([], [], 'k--', lw=0.8, label='DMFT')
        ax.legend(loc='best')
        save(f, os.path.join(out, 'barrido_c_tau%g.png' % tau), dpi=300)
        plt.close(f)


def find_case(roots, tau, c, key):
    """First run among the roots whose comparison.npz has a given key of the case.

    Args:
        roots: folders with one run per case, in order of preference.
        tau, c: case.
        key: prefix of the key, for example 'loss_dmft_'.
    Returns:
        npz, parameters.
    """
    for root in roots:
        folder = os.path.join(root, label(tau, c))
        if os.path.isdir(folder):
            d, par = read_run(folder)
            if any(k.startswith(key + label(tau, c)) for k in d.files):
                return d, par
    raise SystemExit('no run with %s%s in %s' % (key, label(tau, c), roots))


def lazy_figures(networks, dmft, out, taus=(1, 2, 5), cs=(0, 1, 5)):
    """Fig. 4.6: lazy regime, loss of one network (top) and of the DMFT (bottom) for each tau.

    Args:
        networks: root of the network runs.
        dmft: roots with the DMFT runs, in order of preference.
        out: output folder.
        taus, cs: values of tau (one panel each) and of c (one curve each).
    """
    col = dict(zip(cs, plt.get_cmap('plasma')(np.linspace(0, 0.75, len(cs)))))

    def net(tau, c):
        d, par = read_run(os.path.join(networks, label(tau, c)))
        N = int(np.max(par['widths']))
        L = np.asarray(d['loss_net_%s_N%d' % (label(tau, c), N)])[SEED]
        return times(L, float(par['T'])), L, N

    def theory(tau, c):
        d, par = find_case(dmft, tau, c, 'loss_dmft_')
        L = np.asarray(d['loss_dmft_' + label(tau, c)])
        return times(L, float(par['T'])), L

    for tau in taus:
        for row in ('red', 'dmft'):
            f = plt.figure(figsize=PANEL)
            ax = curve_axes(f)
            if row == 'red':
                t, L, N = net(0, 0)
                ax.plot(t, L, '-', color=GRAY, label=r'$\tau = 0$')
                for c in cs:
                    t, L, N = net(tau, c)
                    ax.plot(t, L, '-', color=col[c], label=r'$c = %g$' % c)
                ax.plot([], [], 'k-', label=r'red, $N = %d$' % N)
            else:
                t, L = theory(0, 0)
                ax.plot(t, L, '--', color=GRAY, lw=0.8, label=r'$\tau = 0$')
                for c in cs:
                    t, L = theory(tau, c)
                    ax.plot(t, L, '--', color=col[c], lw=0.8, label=r'$c = %g$' % c)
                ax.plot([], [], 'k--', lw=0.8, label='DMFT')
            ax.set_ylim(bottom=0)
            ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
            ax.yaxis.get_offset_text().set_fontsize(6)
            ax.set_xlabel(r'$t$')
            ax.set_ylabel(r'$\mathcal{L}$')
            ax.legend(loc='best')
            save(f, os.path.join(out, 'perezoso_%s_tau%g.png' % (row, tau)), dpi=300)
            plt.close(f)


def kick_figures(networks, dmft, out, curves=(1000, 4000, 12000, 24000), reference=8000):
    """Fig. 4.7: lazy-regime loss for several widths, and its maximum against the width.

    Args:
        networks: runs of compare.py with tau = 1, c = 1 (any widths, no width repeated).
        dmft: run with the DMFT of the same case.
        out: output folder.
        curves: widths drawn in the first panel.
        reference: width at which the 1/N line passes through the data.
    """
    L_net, T = {}, None
    for folder in networks:
        d, par = read_run(folder)
        lab = label(*par['cases'][0])
        T = float(par['T']) if T is None else T
        for N in par['widths']:
            if N in L_net:
                raise SystemExit('width %d appears twice' % N)
            L_net[N] = np.asarray(d['loss_net_%s_N%d' % (lab, N)]).mean(axis=0)
    widths = sorted(L_net)
    d, _ = read_run(dmft)
    L_th = np.asarray(d['loss_dmft_' + lab])
    cols = plt.get_cmap('viridis')(np.linspace(0.85, 0.0, len(curves)))
    f = plt.figure(figsize=PANEL)
    ax = curve_axes(f)
    for col, N in zip(cols, curves):
        ax.plot(times(L_net[N], T), L_net[N], '-', color=col, label=r'red, $N = %d$' % N)
    ax.plot(times(L_th, T), L_th, '--', color='k', lw=0.8, label='DMFT')
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$\mathcal{L}$')
    ax.legend(loc='upper right')
    save(f, os.path.join(out, 'patada_perdida.png'), dpi=300)
    plt.close(f)
    peak = np.array([L_net[N].max() for N in widths])
    f = plt.figure(figsize=PANEL)
    ax = curve_axes(f)
    W, H = f.get_size_inches()
    x0, y0, w, h = ax.get_position().bounds
    ax.set_position([x0 + 0.12 / W, y0, w - 0.12 / W, h])
    ax.plot(widths, peak, 'o-', color='k', ms=3, label='red')
    NN = np.array([min(widths), max(widths)], dtype=float)
    ref = peak[widths.index(reference)] * float(reference)
    ax.plot(NN, ref / NN, ':', color='0.5', lw=0.8, label=r'$\propto 1/N$')
    ax.axhline(L_th.max(), color='k', ls='--', lw=0.8, label='DMFT')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$N$')
    ax.set_ylabel(r'$\max_t \mathcal{L}$')
    ax.legend(loc='best')
    save(f, os.path.join(out, 'patada_pico.png'), dpi=300)
    plt.close(f)


def linear_figures(networks, closed, out, taus=(0, 1, 2, 5), cs=(0, 1, 5)):
    """Fig. 4.8: deep linear networks against the closed DMFT system.

    Args:
        networks: roots with the linear network runs, in order of preference.
        closed: root whose runs have the closed system in closed/closed.npz.
        out: output folder.
        taus: values of tau with c = 0 (first panel).
        cs: values of c with tau = 1 (second panel), drawn if both runs exist.
    """
    def read(tau, c):
        lab = label(tau, c)
        d, par = find_case(networks, tau, c, 'loss_net_')
        nets = {N: np.asarray(d['loss_net_%s_N%d' % (lab, N)]) for N in par['widths']
                if 'loss_net_%s_N%d' % (lab, N) in d.files}
        z = np.load(os.path.join(closed, lab, 'closed', 'closed.npz'))
        if not bool(z['converged_' + lab]):
            raise SystemExit('%s: the closed system did not converge' % lab)
        Lc = np.asarray(z['loss_' + lab])
        return dict(t=times(Lc, float(par['T'])), net=nets, Lc=Lc, Nmax=max(nets))

    def exists(tau, c):
        return any(os.path.isdir(os.path.join(r, label(tau, c))) for r in networks) and \
            os.path.isfile(os.path.join(closed, label(tau, c), 'closed', 'closed.npz'))

    data = {(tau, 0): read(tau, 0) for tau in taus}
    for c in cs:
        if c != 0 and exists(1, c):
            data[(1, c)] = read(1, c)
    cols = plt.get_cmap('viridis')(np.linspace(0, 0.85, len(taus)))
    color_tau = {tau: (GRAY if tau == 0 else col) for col, tau in zip(cols, taus)}
    color_c = dict(zip((0, 1, 5), plt.get_cmap('plasma')(np.linspace(0, 0.75, 3))))

    def finish(ax, N, name):
        ax.plot([], [], 'k-', label=r'red, $N = %d$' % N)
        ax.plot([], [], 'k--', lw=0.8, label='DMFT')
        ax.set_xlabel(r'$t$')
        ax.set_ylabel(r'$\mathcal{L}$')
        ax.set_ylim(-0.03, 1.05)
        ax.legend(loc='best')
        save(ax.figure, os.path.join(out, name), dpi=300)
        plt.close(ax.figure)

    ax = curve_axes(plt.figure(figsize=PANEL))
    for tau in taus:
        r = data[(tau, 0)]
        ax.plot(r['t'], r['net'][r['Nmax']][SEED], '-', color=color_tau[tau], label=r'$\tau = %g$' % tau)
        ax.plot(r['t'], r['Lc'], '--', color='k', lw=0.8)
    finish(ax, r['Nmax'], 'lineal_tau_c0.png')
    ax = curve_axes(plt.figure(figsize=PANEL))
    r = data[(0, 0)]
    ax.plot(r['t'], r['net'][r['Nmax']][SEED], '-', color=GRAY, label=r'$\tau = 0$')
    ax.plot(r['t'], r['Lc'], '--', color='k', lw=0.8)
    for c in cs:
        if (1, c) not in data:
            continue
        r = data[(1, c)]
        ax.plot(r['t'], r['net'][r['Nmax']][SEED], '-', color=color_c[c], label=r'$c = %g$' % c)
        ax.plot(r['t'], r['Lc'], '--', color='k', lw=0.8)
    finish(ax, r['Nmax'], 'lineal_c_tau1.png')


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='figure', required=True)
    s = sub.add_parser('figure1', help='Figs. 4.1 to 4.3 and C.1 to C.3, nine panels of one run')
    s.add_argument('--run', required=True)
    s = sub.add_parser('tau', help='Fig. 4.4')
    s.add_argument('--rich', required=True, help='root of the runs with gamma = 1')
    s.add_argument('--lazy', required=True, help='root of the runs with gamma = 0.001')
    s = sub.add_parser('momentum', help='Fig. 4.5')
    s.add_argument('--root', required=True, help='root of the runs with gamma = 1')
    s = sub.add_parser('lazy', help='Fig. 4.6')
    s.add_argument('--networks', required=True, help='root of the network runs')
    s.add_argument('--dmft', nargs='+', required=True, help='roots with the DMFT runs, in order')
    s = sub.add_parser('kick', help='Fig. 4.7')
    s.add_argument('--networks', nargs='+', required=True, help='runs with tau = 1, c = 1')
    s.add_argument('--dmft', required=True, help='run with the DMFT of the same case')
    s = sub.add_parser('linear', help='Fig. 4.8')
    s.add_argument('--networks', nargs='+', required=True, help='roots of the linear runs, in order')
    s.add_argument('--closed', required=True, help='root with closed/closed.npz in each case')
    for s in sub.choices.values():
        s.add_argument('--out', default='figures/chapter4')
    return p.parse_args()


def main():
    args = get_args()
    if args.figure == 'figure1':
        figure1(args.run, args.out)
    elif args.figure == 'tau':
        tau_figures(args.rich, args.lazy, args.out)
    elif args.figure == 'momentum':
        momentum_figures(args.root, args.out)
    elif args.figure == 'lazy':
        lazy_figures(args.networks, args.dmft, args.out)
    elif args.figure == 'kick':
        kick_figures(args.networks, args.dmft, args.out)
    elif args.figure == 'linear':
        linear_figures(args.networks, args.closed, args.out)


if __name__ == '__main__':
    main()
