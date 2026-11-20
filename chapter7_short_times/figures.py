import argparse
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from common.plot_style import plt, curve_axes, save, KERNEL_CMAP
from chapter7_short_times import analysis as an
from chapter7_short_times.alpha_beta import COLUMNS

PANEL = (2.87, 1.75)
PANEL_MAP = (2.2, 1.75)
TAUS = (1, 2, 5)
TAU_COLORS = dict(zip(TAUS, plt.get_cmap('viridis')(np.linspace(0.1, 0.8, len(TAUS)))))
REFERENCE = (0.001, 1.0, 0.01)


def axes(fig):
    """Curve axes with extra room on the left for the y label.

    Args:
        fig: matplotlib figure.
    Returns:
        axes.
    """
    ax = curve_axes(fig)
    W, _ = fig.get_size_inches()
    x0, y0, w, h = ax.get_position().bounds
    ax.set_position([x0 + 0.14 / W, y0, w - 0.14 / W, h])
    return ax


def map_axes(fig):
    """Square axes and colorbar axes of a kernel map.

    Args:
        fig: matplotlib figure.
    Returns:
        axes, colorbar axes.
    """
    W, H = fig.get_size_inches()
    bottom, top = 0.30, 0.06
    side = H - bottom - top
    x0 = max((W - side - 0.35) / 2, 0.30)
    ax = fig.add_axes([x0 / W, bottom / H, side / W, side / H])
    cax = fig.add_axes([(x0 + side + 0.08) / W, bottom / H, 0.08 / W, side / H])
    return ax, cax


def kernel_map(path, M, lo, hi):
    """Draw an n x n matrix with a colorbar.

    Args:
        path: output png.
        M: matrix (n, n).
        lo, hi: color limits.
    """
    f = plt.figure(figsize=PANEL_MAP)
    ax, cax = map_axes(f)
    im = ax.imshow(M, cmap=KERNEL_CMAP, vmin=lo, vmax=hi, origin='upper')
    n = M.shape[0]
    ax.set_xticks([0, n - 1]); ax.set_xticklabels(['1', str(n)])
    ax.set_yticks([0, n - 1]); ax.set_yticklabels(['1', str(n)])
    ax.set_xlabel(r'$\nu$', labelpad=-4); ax.set_ylabel(r'$\mu$', labelpad=-4)
    cb = f.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6, width=0.6, length=2)
    cb.outline.set_linewidth(0.6)
    save(f, path, dpi=300)
    plt.close(f)


def read_parameters(folder):
    """parameters.json of a run.

    Args:
        folder: output folder of a script of this chapter.
    Returns:
        dict.
    """
    with open(os.path.join(folder, 'parameters.json'), encoding='utf-8') as f:
        return json.load(f)


def load_sweep(folders):
    """Measurements of several (gamma, N, tau, c), one folder per point, each with one or more runs.

    Args:
        folders: one entry per point: a folder with results.npz, a folder whose subfolders hold
            results.npz, or several run folders joined with commas.
    Returns:
        {(gamma, N, tau, c): dict(t, dPhi, Phi0, seeds, y)}.
    """
    sweep = {}
    for folder in folders:
        if ',' in folder:
            runs = folder.split(',')
        elif os.path.exists(os.path.join(folder, 'results.npz')):
            runs = [folder]
        else:
            runs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(folder, '*', 'results.npz')))
        if not runs:
            raise FileNotFoundError('%s: no results.npz' % folder)
        p = read_parameters(runs[0])
        seeds, points, _, y, _ = an.load_runs(runs)
        for (tau, c), point in points.items():
            point['seeds'] = seeds
            point['y'] = y
            sweep[(float(p['gamma']), int(p['N']), tau, c)] = point
    return sweep


def psi_figures(sweep, psi_theory, out, suffix='', n_map=16000, gamma=0.001, tau=1.0, c=1.0):
    """Maps of Psi^L (theory, networks, difference) and the error against N (Fig. 7.1).

    Args:
        sweep: output of load_sweep.
        psi_theory: theoretical Psi^L (n, n).
        out: output folder.
        suffix: added to the file names ('_mnist' for Appendix E).
        n_map: width of the networks in the maps.
        gamma, tau, c: the point shown.
    """
    Ns = sorted(k[1] for k in sweep if (k[0], k[2], k[3]) == (gamma, tau, c))
    ext = {N: an.psi_extrapolated(sweep[(gamma, N, tau, c)], tau, c) for N in Ns}
    teo, red = psi_theory, ext[n_map][0]
    lo, hi = min(teo.min(), red.min()), max(teo.max(), red.max())
    kernel_map(os.path.join(out, 'psi_teo%s.png' % suffix), teo, lo, hi)
    kernel_map(os.path.join(out, 'psi_red%s.png' % suffix), red, lo, hi)
    dif = 100 * (teo - red) / np.sqrt(np.outer(np.diag(teo), np.diag(teo)))
    v = np.abs(dif).max()
    kernel_map(os.path.join(out, 'psi_dif%s.png' % suffix), dif, -v, v)
    nt = np.linalg.norm(teo)
    err = np.array([100 * np.linalg.norm(teo - ext[N][0]) / nt for N in Ns])
    est = np.array([100 * np.linalg.norm(ext[N][1]) / nt for N in Ns])
    f = plt.figure(figsize=PANEL)
    ax = axes(f)
    ax.plot(Ns, err, 'o-', color='C3', ms=3.5, label='diferencia con la teoría')
    ax.plot(Ns, est, 's--', color='0.4', ms=3.0, mfc='none', label='error estadístico')
    ax.set_xscale('log')
    ax.set_xticks(Ns); ax.set_xticklabels([str(x) for x in Ns])
    ax.minorticks_off()
    ax.set_ylim(0, 1.15 * max(err.max(), est.max()))
    ax.set_xlabel(r'$N$'); ax.set_ylabel('error relativo (%)')
    ax.legend(loc='upper right', frameon=False)
    save(f, os.path.join(out, 'psi_err_N%s.png' % suffix), dpi=300)
    plt.close(f)


def c1_figure(sweep, out, suffix='', gamma=0.001, tau=1.0, c=1.0):
    """Norm of the average linear term C^(1) against N, with its statistical error (Fig. 7.1e).

    Args:
        sweep: output of load_sweep.
        out: output folder.
        suffix: added to the file name.
        gamma, tau, c: the point shown.
    """
    Ns = sorted(k[1] for k in sweep if (k[0], k[2], k[3]) == (gamma, tau, c))
    med, err = [], []
    for N in Ns:
        C1 = an.c1_per_seed(sweep[(gamma, N, tau, c)], tau)[0]
        med.append(np.linalg.norm(C1.mean(0)))
        err.append(np.linalg.norm(C1.std(0, ddof=1)) / np.sqrt(len(C1)))
    med, err = np.array(med), np.array(err)
    f = plt.figure(figsize=PANEL)
    ax = axes(f)
    ax.plot(Ns, med, 's-', color='C3', ms=3.0, label='promedio')
    ax.plot(Ns, err, 'o--', color='0.4', ms=3.0, mfc='none', label='error estadístico')
    ax.set_xscale('log')
    ax.set_xticks(Ns); ax.set_xticklabels([str(x) for x in Ns]); ax.minorticks_off()
    ax.set_ylim(0, 1.6 * max(med.max(), err.max()))
    ax.set_xlabel(r'$N$'); ax.set_ylabel(r'$\Vert\langle\mathcal{C}^{(1)}\rangle\Vert$')
    ax.legend(loc='upper right', frameon=False)
    save(f, os.path.join(out, 'c1_N%s.png' % suffix), dpi=300)
    plt.close(f)


def independence_figures(sweep, psi_theory, out, suffix='', n_entries=(4000, 16000), n_dif=4000):
    """Psi^L of the networks for every (gamma, tau, c): two entries against c, and the largest
    difference with the reference point (Fig. 7.2).

    Args:
        sweep: output of load_sweep.
        psi_theory: theoretical Psi^L (n, n).
        out: output folder.
        suffix: added to the file names.
        n_entries: widths of the panels with two entries.
        n_dif: width of the difference panel.
    """
    H, seeds = {}, {}
    for k, point in sweep.items():
        H[k] = an.psi_extrapolated(point, k[2], k[3])[2]
        seeds[k] = point['seeds'][an.finite_seeds(point['dPhi'])]
    for N in sorted(set(k[1] for k in H)):
        ks = [k for k in H if k[1] == N]
        common = sorted(set.intersection(*(set(seeds[k].tolist()) for k in ks)))
        for k in ks:
            H[k] = H[k][np.isin(seeds[k], common)]
    teo = psi_theory
    n = teo.shape[0]
    iu = np.triu_indices(n)
    scale = np.linalg.norm(teo) / n
    gs = sorted({k[0] for k in H}, reverse=True)
    cs = sorted({k[3] for k in H})
    k_max, k_min = int(np.argmax(teo[iu])), int(np.argmin(teo[iu]))
    e_max = (int(iu[0][k_max]), int(iu[1][k_max]))
    e_min = (int(iu[0][k_min]), int(iu[1][k_min]))

    def style(g):
        return dict(ls='-' if g == 1 else '--', marker='o' if g == 1 else 's', ms=3.0 if g == 1 else 2.2,
                    mfc='none' if g == 1 else None, lw=0.8)

    for N_a in n_entries:
        f = plt.figure(figsize=PANEL)
        ax = axes(f)
        for (mu, nu) in (e_max, e_min):
            values = []
            for g in gs:
                for tau in TAUS:
                    ys = [H[(g, N_a, tau, c)].mean(0)[mu, nu] if (g, N_a, tau, c) in H else np.nan for c in cs]
                    values += ys
                    ax.plot(cs, ys, color=TAU_COLORS[tau], **style(g))
            ax.text(1.4e-2, np.nanmax(values) + 0.04 * (teo.max() - teo.min()),
                    (r'$\Psi^{L}_{%d,%d}$' if max(mu, nu) >= 9 else r'$\Psi^{L}_{%d%d}$') % (mu + 1, nu + 1),
                    fontsize=7, va='bottom')
        ax.set_xscale('log')
        ax.set_xlabel(r'$c$'); ax.set_ylabel(r'$\Psi^{L}_{\mu\nu}$')
        lo, hi = teo[e_min], teo[e_max]
        ax.set_ylim(lo - 0.25 * (hi - lo), hi + 0.35 * (hi - lo))
        save(f, os.path.join(out, 'indep_entradas_N%d%s.png' % (N_a, suffix)), dpi=300)
        plt.close(f)

    ref = (REFERENCE[0], n_dif, REFERENCE[1], REFERENCE[2])
    stat = np.median(100 * H[ref].std(0, ddof=1)[iu] / np.sqrt(len(H[ref])) / scale)
    f = plt.figure(figsize=PANEL)
    ax = axes(f)
    ax.axhline(stat, color='0.4', lw=0.8, ls=':')
    ax.text(0.03, stat * 0.55, 'error estadístico', color='0.3', fontsize=6,
            transform=ax.get_yaxis_transform(), va='top')
    for g in gs:
        for tau in TAUS:
            xs, ys = [], []
            for c in cs:
                k = (g, n_dif, tau, c)
                if k in H and k != ref:
                    xs.append(c)
                    ys.append(max(np.abs(100 * (H[k] - H[ref]).mean(0)[iu] / scale).max(), 1e-6))
            ax.plot(xs, ys, color=TAU_COLORS[tau], **style(g))
    for tau in TAUS:
        ax.plot([], [], '-', color=TAU_COLORS[tau], label=r'$\tau = %d$' % tau)
    ax.plot([], [], 'k-', marker='o', mfc='none', ms=3.0, label=r'$\gamma = 1$')
    ax.plot([], [], 'k--', marker='s', ms=2.2, label=r'$\gamma = 10^{-3}$')
    ax.legend(loc='center left', ncol=2, frameon=False, columnspacing=0.8, bbox_to_anchor=(0.0, 0.55))
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_ylim(top=3 * stat)
    ax.set_xlabel(r'$c$'); ax.set_ylabel('diferencia máxima (%)')
    save(f, os.path.join(out, 'indep_dif%s.png' % suffix), dpi=300)
    plt.close(f)


def validity_figures(sweep, psi_theory, out, gamma=0.001, N=4000, taus=(1, 5), cs=(0.1, 1.0, 10.0)):
    """Growth of the kernel against c t^2 |Psi^L| and their relative error, one pair per tau (Fig. 7.3).

    Args:
        sweep: output of load_sweep.
        psi_theory: theoretical Psi^L (n, n).
        out: output folder.
        gamma, N: the networks shown.
        taus, cs: one pair of panels per tau, one curve per c.
    """
    colors = dict(zip(cs, plt.get_cmap('plasma')(np.linspace(0.1, 0.75, len(cs)))))
    nt = np.linalg.norm(psi_theory)
    for tau in taus:
        val = {c: an.validity(sweep[(gamma, N, float(tau), float(c))], tau, c, psi_theory) for c in cs}
        for name in ('val_crec', 'val_err_t'):
            f = plt.figure(figsize=PANEL)
            ax = axes(f)
            for c in cs:
                r = val[c]
                t = r['t']
                if name == 'val_crec':
                    ax.plot(t, r['growth'], '-', color=colors[c], lw=1.0, label=r'$c = %g$' % c)
                    ax.plot(t, c * t ** 2 * nt, ':', color=colors[c], lw=1.0)
                    ax.plot([r['t10_theory']], [np.interp(r['t10_theory'], t, r['growth'])], 'v',
                            color=colors[c], ms=3.5)
                else:
                    ax.plot(t, r['eps_theory'], '-', color=colors[c], lw=1.0, label=r'$c = %g$' % c)
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set_xlim(0.8 * t[0], 1.25 * t[-1])
            ax.set_xlabel(r'$t$')
            if name == 'val_crec':
                ax.plot([], [], 'k-', label='red')
                ax.plot([], [], 'k:', label=r'$c\,t^{2}\Vert\Psi^{L}\Vert$')
                ax.set_ylabel(r'$\Vert\langle\Phi^{L}(t,t)-\Phi^{L}(0,0)\rangle\Vert$')
                ax.legend(loc='upper left', frameon=False, ncol=2, columnspacing=0.8)
            else:
                ax.axhline(0.1, color='0.4', lw=0.6, ls='--')
                ax.set_ylim(5e-3, 2)
                ax.set_ylabel('error relativo')
                ax.legend(loc='upper left', frameon=False)
            save(f, os.path.join(out, '%s_tau%d.png' % (name, tau)), dpi=300)
            plt.close(f)


def perpendicular(Psi, Phi0):
    """Part of Psi orthogonal to Phi0 (Frobenius product).

    Args:
        Psi, Phi0: (n, n).
    Returns:
        Psi - <Psi, Phi0_hat> Phi0_hat.
    """
    u = Phi0 / np.linalg.norm(Phi0)
    return Psi - np.sum(Psi * u) * u


def spectrum_figures(sweep, psi_theory, out, gamma=0.001, N=16000, tau=1.0, c=1.0, n_boot=300):
    """Eigenvalues of Psi^L and of its part orthogonal to Phi0, theory and networks (Fig. 7.4).

    Args:
        sweep: output of load_sweep.
        psi_theory: theoretical Psi^L (n, n).
        out: output folder.
        gamma, N, tau, c: the point shown.
        n_boot: bootstrap resamplings of the seeds for the error bars.
    """
    point = sweep[(gamma, N, tau, c)]
    H = an.psi_extrapolated(point, tau, c)[2]
    Phi0 = point['Phi0'][an.finite_seeds(point['dPhi'])]
    n = len(H)

    def spectra(Psi, P0):
        return (np.sort(np.linalg.eigvalsh(Psi))[::-1],
                np.sort(np.linalg.eigvalsh(perpendicular(Psi, P0)))[::-1])

    net_psi, net_perp = spectra(H.mean(0), Phi0.mean(0))
    th_psi, th_perp = spectra(psi_theory, Phi0.mean(0))
    rng = np.random.default_rng(0)
    boot = [spectra(H[i].mean(0), Phi0[i].mean(0)) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    err_psi = np.std([b[0] for b in boot], axis=0)
    err_perp = np.std([b[1] for b in boot], axis=0)
    k = np.arange(1, len(th_psi) + 1)
    for name, th, net, err in (('esp_psi', th_psi, net_psi, err_psi),
                               ('esp_psi_perp', th_perp, net_perp, err_perp)):
        f = plt.figure(figsize=PANEL)
        ax = axes(f)
        ax.axhline(0, color='0.6', lw=0.6)
        ax.plot(k, th, 'o', color='k', ms=4, mfc='none', label='teoría')
        ax.errorbar(k, net, yerr=err, fmt='s', color='C3', ms=2.5, elinewidth=0.8, capsize=1.5,
                    label='simulaciones')
        ax.set_xticks(k)
        ax.set_xlabel(r'$k$'); ax.set_ylabel(r'$\lambda_k$')
        ax.legend(loc='upper right', frameon=False)
        save(f, os.path.join(out, name + '.png'), dpi=300)
        plt.close(f)


def cka_figures(sweep, psi_theory, out, gamma=0.001, N=4000, tau=1.0, cs=(1.0, 5.0, 10.0)):
    """CKA of the networks against the CKA of Phi0 + c t^2 Psi^L, and (CKA(t) - CKA(0))/(c t^2)
    against alpha (Fig. 7.5).

    Args:
        sweep: output of load_sweep.
        psi_theory: theoretical Psi^L (n, n).
        out: output folder.
        gamma, N, tau: the networks shown.
        cs: one curve per c.
    """
    colors = dict(zip(cs, plt.get_cmap('plasma')(np.linspace(0.1, 0.75, len(cs)))))
    f = plt.figure(figsize=PANEL)
    ax = axes(f)
    f2 = plt.figure(figsize=PANEL)
    ax2 = axes(f2)
    for c in cs:
        point = sweep[(gamma, N, float(tau), float(c))]
        y = point['y']
        r = an.network_alignment(point, point['seeds'], y, tau, c)
        t = r['t']
        n = len(y)
        H = np.eye(n) - np.ones((n, n)) / n
        Yt = H @ np.outer(y, y) @ H
        Yv = Yt / np.linalg.norm(Yt)
        Phi0 = r['B0'].sum(0) / r['c0'].sum()
        A_th = np.array([an.cosine(H @ (Phi0 + c * s ** 2 * psi_theory) @ H, Yv) for s in t])
        R = r['CKA']
        sel = t <= 2.0
        ax.plot(t[sel], R['A'][sel], '-', color=colors[c], lw=1.0, label=r'$c = %g$' % c)
        ax.plot(t[sel], A_th[sel], '--', color=colors[c], lw=0.9)
        alpha = float(np.sum(psi_theory * an.directions(Phi0, y)['CKA'][1]))
        s2 = t <= 0.5
        ax2.fill_between(t[s2], (R['curve'] - R['curve_err'])[s2], (R['curve'] + R['curve_err'])[s2],
                         color=colors[c], alpha=0.2, lw=0)
        ax2.plot(t[s2], R['curve'][s2], '-', color=colors[c], lw=1.0, label=r'$c = %g$' % c)
    ax.plot([], [], 'k-', label='simulaciones'); ax.plot([], [], 'k--', label='teoría')
    ax.set_xlabel(r'$t$'); ax.set_ylabel('CKA')
    ax.legend(loc='upper left', frameon=False, ncol=2, columnspacing=0.8)
    save(f, os.path.join(out, 'cka_t_c_tau%g.png' % tau), dpi=300)
    plt.close(f)
    ax2.axhline(alpha, color='k', ls='--', lw=0.9, label='teoría')
    ax2.axhline(0, color='0.6', lw=0.6)
    ax2.set_xlabel(r'$t$'); ax2.set_ylabel(r'$\delta\mathrm{CKA}/(c\,t^{2})$')
    ax2.legend(loc='lower right', frameon=False, ncol=2, columnspacing=0.8)
    save(f2, os.path.join(out, 'cka_coef_c_tau%g.png' % tau), dpi=300)
    plt.close(f2)


def read_table(path, dataset, metric='CKA'):
    """Rows of a table.txt of alpha_beta.py, sorted by beta.

    Args:
        path: table.txt.
        dataset: 'cifar10' or 'mnist'.
        metric: 'KA' or 'CKA'.
    Returns:
        {column: array}.
    """
    with open(path, encoding='utf-8') as f:
        rows = [l.rstrip('\n').split('\t') for l in f if l.strip() and not l.startswith('#')][1:]
    rows = [r for r in rows if r[0] == dataset and r[2] == metric]
    rows.sort(key=lambda r: float(r[1]))
    return {k: np.array([float(r[i]) for r in rows]) for i, k in enumerate(COLUMNS) if i not in (0, 2)}


def beta_figure(table, dataset, out):
    """Theoretical and measured alpha of the CKA against beta (Fig. 7.6).

    Args:
        table: table.txt of alpha_beta.py.
        dataset: 'cifar10' or 'mnist'.
        out: output folder.
    """
    d = read_table(table, dataset)
    b, th, eth = d['beta'], d['alpha_theory'], d['err_theory']
    net, enet = d['alpha_net_t5'], d['err_net_t5']
    f = plt.figure(figsize=PANEL)
    ax = axes(f)
    ax.axhline(0, color='0.6', lw=0.6)
    ax.fill_between(b, th - eth, th + eth, color='0.8', lw=0)
    ax.plot(b, th, '-', color='k', lw=0.9, label='teoría')
    ax.errorbar(b, net, yerr=enet, fmt='s', color='C3', ms=2.5, elinewidth=0.8, capsize=1.5,
                label='simulaciones')
    ax.set_xscale('log')
    ax.set_xticks([0.1, 0.2, 0.4, 0.8, 1.5, 3]); ax.set_xticklabels(['0.1', '0.2', '0.4', '0.8', '1.5', '3'])
    ax.minorticks_off()
    ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'$\alpha$')
    ax.legend(loc='upper left', frameon=False)
    save(f, os.path.join(out, 'kappa_beta_cka_%s_N%d.png' % (dataset, d['N_net'][0])), dpi=300)
    plt.close(f)


def activation_figure(out, betas=(0.1, 0.4, 0.8, 1.5, 3.0)):
    """phi(h) = tanh(beta h)/beta for several beta (Fig. 7.6c).

    Args:
        out: output folder.
        betas: one curve per beta.
    """
    h = np.linspace(-3, 3, 400)
    colors = dict(zip(betas, plt.get_cmap('viridis')(np.linspace(0.05, 0.85, len(betas)))))
    f = plt.figure(figsize=PANEL)
    ax = axes(f)
    ax.plot(h, h, ':', color='0.5', lw=0.8, label=r'$\phi(h) = h$')
    for b in betas:
        ax.plot(h, np.tanh(b * h) / b, '-', color=colors[b], lw=1.0, label=r'$\beta = %g$' % b)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xlabel(r'$h$'); ax.set_ylabel(r'$\phi(h)$')
    ax.legend(loc='upper left', frameon=False, ncol=2, columnspacing=0.8)
    save(f, os.path.join(out, 'activacion_beta.png'), dpi=300)
    plt.close(f)


B_MIN = 0.2
BETA_TICKS = (0.2, 0.4, 1, 3)


def narrow_axes(fig):
    """Curve axes of the Appendix E panels.

    Args:
        fig: matplotlib figure.
    Returns:
        axes.
    """
    W, H = fig.get_size_inches()
    left, right, bottom, top = 0.52, 0.06, 0.36, 0.08
    return fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - bottom - top) / H])


def beta_axes(ax):
    """Log beta axis with the ticks of the Appendix E panels, and the alpha label.

    Args:
        ax: matplotlib axes.
    """
    ax.set_xscale('log')
    ax.set_xticks(BETA_TICKS); ax.set_xticklabels(['%g' % x for x in BETA_TICKS]); ax.minorticks_off()
    ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'$\alpha$')


def samples_figure(tables, dataset, out):
    """alpha of the CKA against beta for several choices of the n images, one color each (Fig. E.3).

    Args:
        tables: table.txt of alpha_beta.py, one per data seed.
        dataset: 'cifar10' or 'mnist'.
        out: output folder.
    """
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, len(tables)))
    f = plt.figure(figsize=PANEL)
    ax = narrow_axes(f)
    ax.axhline(0, color='0.6', lw=0.6)
    for table, col in zip(tables, colors):
        d = read_table(table, dataset)
        m = d['beta'] >= B_MIN - 1e-9
        ax.plot(d['beta'][m], d['alpha_theory'][m], '-', color=col, lw=0.8)
        ax.errorbar(d['beta'][m], d['alpha_net_t10'][m], yerr=d['err_net_t10'][m], fmt='s', color=col,
                    ms=1.8, elinewidth=0.5, capsize=0)
    beta_axes(ax)
    save(f, os.path.join(out, 'muestras_%s.png' % dataset), dpi=300)
    plt.close(f)


def n_images_figure(tables, ns, dataset, out, legend=False):
    """alpha of the CKA against beta for different numbers of images n (Fig. E.4).

    Args:
        tables: table.txt of alpha_beta.py, one per n.
        ns: the n of each table.
        dataset: 'cifar10' or 'mnist'.
        out: output folder.
        legend: draw the legend.
    """
    colors = dict(zip(ns, plt.get_cmap('viridis')(np.linspace(0.05, 0.85, len(ns)))))
    f = plt.figure(figsize=PANEL)
    ax = narrow_axes(f)
    ax.axhline(0, color='0.6', lw=0.6)
    for table, n in zip(tables, ns):
        d = read_table(table, dataset)
        m = d['beta'] >= B_MIN - 1e-9
        ax.plot(d['beta'][m], d['alpha_theory'][m], '-', color=colors[n], lw=0.9, label=r'$n = %d$' % n)
        ax.errorbar(d['beta'][m], d['alpha_net_t5'][m], yerr=d['err_net_t5'][m], fmt='s', color=colors[n],
                    ms=2.0, elinewidth=0.6, capsize=0)
    beta_axes(ax)
    if legend:
        ax.legend(loc='best', frameon=False, fontsize=6)
    save(f, os.path.join(out, 'n_%s.png' % dataset), dpi=300)
    plt.close(f)


def load_theory(folder):
    """Theoretical Psi^L, averaged over the networks of psi_theory.py.

    Args:
        folder: output of psi_theory.py.
    Returns:
        (n, n).
    """
    return np.load(os.path.join(folder, 'results.npz'))['psi'].mean(0)


def get_args():
    p = argparse.ArgumentParser(description='Figures of Chapter 7 and Appendix E.')
    sub = p.add_subparsers(dest='figure', required=True)

    def command(name, help, theory=True, points=True):
        q = sub.add_parser(name, help=help)
        if theory:
            q.add_argument('--theory', type=str, required=True, help='output of psi_theory.py')
        if points:
            q.add_argument('--points', type=str, nargs='+', required=True,
                           help='outputs of measure_network.py, one per (gamma, N, tau, c); a folder whose '
                                'subfolders are runs of the same point, or runs joined with commas')
        q.add_argument('--out', type=str, default='figures/chapter7')
        return q

    q = command('psi', 'maps of Psi^L and error against N (psi_*, psi_err_N)')
    q.add_argument('--suffix', type=str, default='')
    q.add_argument('--n_map', type=int, default=16000, help='width of the networks in the maps')
    q = command('c1', 'linear term against N (c1_N)', theory=False)
    q.add_argument('--suffix', type=str, default='')
    q = command('independence', 'Psi^L against gamma, tau and c (indep_*)')
    q.add_argument('--suffix', type=str, default='')
    q.add_argument('--n_entries', type=int, nargs='+', default=[4000, 16000],
                   help='widths of the panels with two entries')
    command('validity', 'growth of the kernel and relative error (val_crec_tau*, val_err_t_tau*)')
    command('spectrum', 'eigenvalues of Psi^L and of its part orthogonal to Phi0 (esp_psi*)')
    command('cka', 'CKA against t and its initial change (cka_t_c_tau1, cka_coef_c_tau1)')
    q = command('beta', 'alpha against beta (kappa_beta_cka_*)', theory=False, points=False)
    q.add_argument('--table', type=str, required=True, help='table.txt of alpha_beta.py')
    q.add_argument('--dataset', type=str, required=True, choices=['mnist', 'cifar10'])
    command('activation', 'tanh(beta h)/beta (activacion_beta)', theory=False, points=False)
    q = command('samples', 'alpha against beta for several data seeds (muestras_*)', theory=False, points=False)
    q.add_argument('--tables', type=str, nargs='+', required=True,
                   help='table.txt of alpha_beta.py, one per data seed')
    q.add_argument('--dataset', type=str, required=True, choices=['mnist', 'cifar10'])
    q = command('n_images', 'alpha against beta for several n (n_*)', theory=False, points=False)
    q.add_argument('--tables', type=str, nargs='+', required=True, help='table.txt of alpha_beta.py, one per n')
    q.add_argument('--ns', type=int, nargs='+', required=True, help='the n of each table')
    q.add_argument('--dataset', type=str, required=True, choices=['mnist', 'cifar10'])
    q.add_argument('--legend', action='store_true')
    return p.parse_args()


def main():
    a = get_args()
    sweep = load_sweep(a.points) if 'points' in a else None
    psi = load_theory(a.theory) if 'theory' in a else None
    if a.figure == 'psi':
        psi_figures(sweep, psi, a.out, a.suffix, n_map=a.n_map)
    elif a.figure == 'c1':
        c1_figure(sweep, a.out, a.suffix)
    elif a.figure == 'independence':
        independence_figures(sweep, psi, a.out, a.suffix, n_entries=a.n_entries)
    elif a.figure == 'validity':
        validity_figures(sweep, psi, a.out)
    elif a.figure == 'spectrum':
        spectrum_figures(sweep, psi, a.out)
    elif a.figure == 'cka':
        cka_figures(sweep, psi, a.out)
    elif a.figure == 'beta':
        beta_figure(a.table, a.dataset, a.out)
    elif a.figure == 'activation':
        activation_figure(a.out)
    elif a.figure == 'samples':
        samples_figure(a.tables, a.dataset, a.out)
    elif a.figure == 'n_images':
        if len(a.tables) != len(a.ns):
            raise ValueError('--tables and --ns must have the same length')
        n_images_figure(a.tables, a.ns, a.dataset, a.out, legend=a.legend)


if __name__ == '__main__':
    main()
