"""Figures of Chapter 5 and Appendix D, one subcommand per kind of figure."""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib.pyplot as plt

from common.plot_style import curve_axes, save

DIAGRAM_SIZE = (2.87, 2.87 * 5.0 / 6.0)
AXES_ASPECT = 401.0 / 392.0
RANGE_BELOW = 3.0
PANEL = (2.87, 1.75)
GRAY = '0.6'
RICH = (0.0, 0.0)
LAZY = (-6.0, -3.0)
TAUS = (0, 1, 2, 5, 10, 100, 1000)
LINE_CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
CKA_CS = (0.0, 1e-3, 1.0, 10.0)
CKA_LABELS = {0.0: r'$c = 0$', 1e-3: r'$c = 10^{-3}$', 1.0: r'$c = 1$', 10.0: r'$c = 10$'}


def read_chunks(case, N):
    """Results and parameters of the chunks of one diagram of phase_diagram.py.

    Args:
        case: output folder of the diagram (any depth of subfolders).
        N: width.
    Returns:
        list of (npz, parameters), sorted by file name.
    """
    out = []
    for path in sorted(glob.glob(os.path.join(case, '**', 'results_N%d_*.npz' % N), recursive=True)):
        lab = os.path.basename(path)[len('results_'):-len('.npz')]
        with open(os.path.join(os.path.dirname(path), 'parameters_%s.json' % lab)) as f:
            out.append((np.load(path), json.load(f)))
    if not out:
        raise SystemExit('no results for N = %d in %s' % (N, case))
    return out


def assemble(case, N):
    """Final accuracy of a whole diagram, joining its chunks.

    Args:
        case: output folder of the diagram.
        N: width.
    Returns:
        gammas, etas (increasing), accuracy (etas, gammas).
    """
    chunks = read_chunks(case, N)
    etas = np.concatenate([np.asarray(z['etas']) for z, _ in chunks])
    order = np.argsort(etas)
    etas = etas[order]
    every = np.sort(np.asarray(chunks[0][0]['etas_all']))
    if len(etas) != len(every) or not np.allclose(etas, every):
        raise SystemExit('chunks with gaps or overlaps in %s, N = %d' % (case, N))
    acc = np.concatenate([np.asarray(z['acc']) for z, _ in chunks], axis=0)[order]
    return np.asarray(chunks[0][0]['gammas']), etas, acc


def join(parts, step=0.5):
    """Join diagrams with the same log10 step into one grid; what was not run is nan.

    Args:
        parts: list of (gammas, etas, accuracy).
        step: log10 step of both grids.
    Returns:
        gammas, etas, accuracy of the joined grid.
    """
    lgs = np.concatenate([np.log10(p[0]) for p in parts])
    les = np.concatenate([np.log10(p[1]) for p in parts])
    LG = np.arange(lgs.min(), lgs.max() + step / 2, step)
    LE = np.arange(les.min(), les.max() + step / 2, step)
    acc = np.full((len(LE), len(LG)), np.nan)
    done = np.zeros_like(acc, dtype=bool)
    for g, e, a in parts:
        jj = np.rint((np.log10(g) - LG[0]) / step).astype(int)
        ii = np.rint((np.log10(e) - LE[0]) / step).astype(int)
        if not (np.allclose(LG[jj], np.log10(g)) and np.allclose(LE[ii], np.log10(e))):
            raise SystemExit('the grids do not share the step')
        if done[np.ix_(ii, jj)].any():
            raise SystemExit('overlapping diagrams')
        acc[np.ix_(ii, jj)] = a
        done[np.ix_(ii, jj)] = True
    return 10.0 ** LG, 10.0 ** LE, acc


def atanasov_convention(etas, acc, decades=RANGE_BELOW):
    """Keep, for each gamma, only the etas in [eta*/10^decades, eta*], as Atanasov et al.

    eta* is the first eta, going down from the largest, from which no eta diverges in
    the next decades (or down to the edge of the grid).

    Args:
        etas: increasing etas.
        acc: accuracy (etas, gammas), nan where the training diverged.
        decades: decades shown below eta*.
    Returns:
        accuracy with nan outside the kept band.
    """
    out = np.full_like(acc, np.nan)
    le = np.log10(etas)
    for j in range(acc.shape[1]):
        alive = np.isfinite(acc[:, j])
        for i in range(len(etas) - 1, -1, -1):
            if not alive[i]:
                continue
            sel = (le >= le[i] - decades - 1e-9) & (le <= le[i] + 1e-9)
            if alive[sel].all():
                out[sel, j] = acc[sel, j]
                break
    return out


def diagram_panel(gammas, etas, acc, path):
    """Final test accuracy in the plane (log10 gamma, log10 eta), divergences in black.

    Args:
        gammas, etas: grids, etas increasing.
        acc: accuracy (etas, gammas).
        path: path of the png; the pdf gets the same name.
    """
    fig, ax = plt.subplots(figsize=DIAGRAM_SIZE)
    lg, le = np.log10(gammas), np.log10(etas)
    dg, de = lg[1] - lg[0], le[1] - le[0]
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad(color='black')
    im = ax.imshow(acc, origin='lower', aspect='auto', cmap=cmap, vmin=0.0, vmax=1.0,
                   extent=[lg[0] - dg / 2, lg[-1] + dg / 2, le[0] - de / 2, le[-1] + de / 2])
    ax.set_box_aspect(AXES_ASPECT)
    ax.set_xlabel(r'$\log_{10}\gamma$')
    ax.set_ylabel(r'$\log_{10}\eta$')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for ext in ('.png', '.pdf'):
        fig.savefig(os.path.splitext(path)[0] + ext, dpi=300, bbox_inches='tight')
    plt.close(fig)


def diagram(cases, N, path):
    """Figs. 5.1 to 5.4 and D.1 to D.5: one diagram, joining several runs if given.

    Args:
        cases: output folders of phase_diagram.py for the same (tau, c); more than one are
            joined into a single grid (the extended diagram).
        N: width.
        path: path of the png.
    """
    parts = [assemble(c, N) for c in cases]
    g, e, acc = parts[0] if len(parts) == 1 else join(parts)
    diagram_panel(g, e, atanasov_convention(e, acc), path)


def line_points(root):
    """One entry per point of lazy_line.py, with its trajectories.

    Args:
        root: folder with the outputs of lazy_line.py (any depth of subfolders).
    Returns:
        list of dicts with N, gamma, eta, c, t, acc, cka, loss_test and L_max.
    """
    points = []
    for path in sorted(glob.glob(os.path.join(root, '**', 'results_*.npz'), recursive=True)):
        lab = os.path.basename(path)[len('results_'):-len('.npz')]
        folder = os.path.dirname(path)
        if not os.path.exists(os.path.join(folder, 'table_%s.txt' % lab)):
            continue
        with open(os.path.join(folder, 'parameters_%s.json' % lab)) as f:
            par = json.load(f)
        z = np.load(path)
        for i, k in enumerate(z['indices']):
            p = dict(N=int(par['N']), gamma=float(z['gamma'][i]), eta=float(z['eta'][i]), c=float(z['c'][i]))
            for name in ('acc', 'cka', 'loss_test'):
                p[name] = z['%s_%d' % (name, k)]
            p['t'] = z['steps_%d' % k] * float(par['dt'])
            p['L_max'] = float(np.max(p['loss_test']))
            points.append(p)
    return points


def c_text(c):
    """Legend label of a value of c.

    Args:
        c: initial momentum.
    Returns:
        str.
    """
    if c == 0:
        return r'$c = 0$'
    e = np.log10(c)
    if abs(e - round(e)) < 1e-9:
        return r'$c = 10^{%d}$' % round(e) if round(e) not in (0, 1) else r'$c = %g$' % c
    return r'$c = %g$' % c


def lazy_figures(root, out):
    """Fig. 5.5: test accuracy against time on the line eta = gamma^2, and the loss peak against c.

    Args:
        root: outputs of lazy_line.py.
        out: output folder.
    """
    points = line_points(root)
    Ns = sorted({p['N'] for p in points})
    cs_pos = [c for c in sorted({p['c'] for p in points}) if c > 0]
    color = {0.0: GRAY}
    color.update(dict(zip(cs_pos, plt.get_cmap('plasma')(np.linspace(0, 0.85, len(cs_pos))))))
    for N in Ns:
        rs = sorted([p for p in points if p['N'] == N], key=lambda p: p['c'])
        f = plt.figure(figsize=PANEL)
        ax = curve_axes(f)
        for p in rs:
            ax.plot(p['t'], p['acc'], '-', color=color[p['c']], lw=1.4 if p['c'] == 0 else 1.0, label=c_text(p['c']))
        ax.set_xscale('log')
        ax.set_xlabel(r'$t$')
        ax.set_ylabel('accuracy')
        ax.set_ylim(-0.03, 1.05)
        if N == Ns[0]:
            ax.legend(loc='lower left', bbox_to_anchor=(0.0, 0.16), ncol=2)
        save(f, os.path.join(out, 'cap5_accuracy_N%d.png' % N), dpi=300)
        plt.close(f)
    f = plt.figure(figsize=PANEL)
    ax = curve_axes(f)
    W, H = f.get_size_inches()
    x0, y0, w, h = ax.get_position().bounds
    ax.set_position([x0 + 0.12 / W, y0, w - 0.12 / W, h])
    marks = {Ns[0]: 'o-', Ns[-1]: 's-'}
    for N, col in zip(Ns, ('k', '0.5')):
        rs = sorted([p for p in points if p['N'] == N and p['c'] > 0], key=lambda p: p['c'])
        ax.plot([p['c'] for p in rs], [p['L_max'] for p in rs], marks.get(N, 'o-'), color=col, ms=3,
                label=r'$N = %d$' % N)
    cc = np.array([min(cs_pos), max(cs_pos)])
    ref = [p for p in points if p['N'] == Ns[0] and p['c'] == cc[0]][0]['L_max']
    ax.plot(cc, ref * cc / cc[0], ':', color='0.6', lw=0.8, label=r'$\propto c$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$c$')
    ax.set_ylabel(r'$\mathcal{L}_{\max}$')
    ax.legend(loc='best')
    save(f, os.path.join(out, 'cap5_pico_vs_c.png'), dpi=300)
    plt.close(f)


def series(case, N, point):
    """CKA against time of one point of a diagram.

    Args:
        case: output folder of phase_diagram.py.
        N: width.
        point: (log10 eta, log10 gamma).
    Returns:
        t, CKA; t = step dt, with dt = 1 when tau = 0 (the step is then eta N grad).
    """
    for z, par in read_chunks(case, N):
        for i, e in enumerate(z['etas']):
            for j, g in enumerate(z['gammas']):
                if (round(np.log10(e), 2), round(np.log10(g), 2)) == point:
                    dt = 1.0 if float(par['tau']) == 0 else float(par['dt'])
                    return np.asarray(z['steps_%d_%d' % (i, j)]) * dt, np.asarray(z['cka_%d_%d' % (i, j)])
    raise SystemExit('point %s not found in %s' % (point, case))


def cka_axes(f):
    """Curve axes with room for four-digit CKA values.

    Args:
        f: figure.
    Returns:
        axes with logarithmic time.
    """
    ax = curve_axes(f)
    W, H = f.get_size_inches()
    x0, y0, w, h = ax.get_position().bounds
    ax.set_position([x0 + 0.14 / W, y0, w - 0.14 / W, h])
    ax.set_xscale('log')
    ax.set_xlabel(r'$t$')
    ax.set_ylabel('CKA')
    return ax


def cka_figures(rich, lazy, rich_large_tau, lazy_large_tau, rich_c, line, out):
    """Figs. 5.6 and 5.7: CKA with the task against time, rich (gamma = 1) and lazy (gamma = 1e-3).

    Args:
        rich, lazy: roots with one folder tau<tau>_c0 per tau = 0, 1, 2, 5, single-point runs.
        rich_large_tau, lazy_large_tau: the same for tau = 10, 100, 1000.
        rich_c: root with tau1_c<c> for c = 0.001, 1, 10 at gamma = 1.
        line: outputs of lazy_line.py (the lazy point with initial momentum).
        out: output folder.
    """
    f = plt.figure(figsize=PANEL)
    ax = cka_axes(f)
    for point, root, col, lab in ((RICH, rich, 'C3', r'$\gamma = 1$'), (LAZY, lazy, 'C0', r'$\gamma = 10^{-3}$')):
        t, ck = series(os.path.join(root, 'tau0_c0'), 64, point)
        ax.plot(t, ck, '-', color=col, label=lab)
    ax.legend(loc='upper left')
    save(f, os.path.join(out, 'cka_rico_perezoso.png'), dpi=300)
    plt.close(f)
    col_tau = dict(zip(TAUS, [GRAY] + list(plt.get_cmap('viridis')(np.linspace(0, 0.9, len(TAUS) - 1)))))
    f = plt.figure(figsize=PANEL)
    ax = cka_axes(f)
    for point, root, large, ls in ((RICH, rich, rich_large_tau, '-'), (LAZY, lazy, lazy_large_tau, '--')):
        for tau in TAUS:
            t, ck = series(os.path.join(root if tau <= 5 else large, 'tau%d_c0' % tau), 64, point)
            ax.plot(t, ck, ls, color=col_tau[tau], label=(r'$\tau = %d$' % tau) if point == RICH else None)
    ax.plot([], [], 'k-', label=r'$\gamma = 1$')
    ax.plot([], [], 'k--', label=r'$\gamma = 10^{-3}$')
    ax.legend(loc='upper left', ncol=2, fontsize=6, columnspacing=0.8, handlelength=1.5, labelspacing=0.25)
    save(f, os.path.join(out, 'cka_tau.png'), dpi=300)
    plt.close(f)
    col_c = dict(zip(LINE_CS, plt.get_cmap('plasma')(np.linspace(0, 0.85, len(LINE_CS)))))
    col_c[0.0] = GRAY
    points = line_points(line)
    for N in (64, 1024):
        for regime in ('rico', 'perezoso'):
            f = plt.figure(figsize=PANEL)
            ax = cka_axes(f)
            for c in CKA_CS:
                if regime == 'rico':
                    case = os.path.join(rich, 'tau1_c0') if c == 0 else os.path.join(rich_c, 'tau1_c%g' % c)
                    t, ck = series(case, N, RICH)
                else:
                    p = [q for q in points if q['N'] == N and abs(q['c'] - c) < 1e-12 * max(c, 1)][0]
                    t, ck = p['t'], p['cka']
                ax.plot(t, ck, '-', color=col_c[c], lw=1.4 if c == 0 else 1.0, label=CKA_LABELS[c])
            if N == 64 and regime == 'rico':
                ax.legend(loc='upper left')
            save(f, os.path.join(out, 'cka_c_%s_N%d.png' % (regime, N)), dpi=300)
            plt.close(f)


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='figure', required=True)
    s = sub.add_parser('diagram', help='Figs. 5.1 to 5.4 and D.1 to D.5, one diagram per call')
    s.add_argument('--cases', nargs='+', required=True, help='output folders of phase_diagram.py; '
                   'several are joined into one grid')
    s.add_argument('--N', type=int, required=True)
    s.add_argument('--name', required=True, help='file name of the panel, without extension')
    s = sub.add_parser('lazy', help='Fig. 5.5')
    s.add_argument('--root', required=True, help='outputs of lazy_line.py')
    s = sub.add_parser('cka', help='Figs. 5.6 and 5.7')
    s.add_argument('--rich', required=True)
    s.add_argument('--lazy', required=True)
    s.add_argument('--rich_large_tau', required=True)
    s.add_argument('--lazy_large_tau', required=True)
    s.add_argument('--rich_c', required=True)
    s.add_argument('--line', required=True, help='outputs of lazy_line.py')
    for s in sub.choices.values():
        s.add_argument('--out', default='figures/chapter5')
    return p.parse_args()


def main():
    args = get_args()
    if args.figure == 'diagram':
        diagram(args.cases, args.N, os.path.join(args.out, args.name + '.png'))
    elif args.figure == 'lazy':
        lazy_figures(args.root, args.out)
    elif args.figure == 'cka':
        cka_figures(args.rich, args.lazy, args.rich_large_tau, args.lazy_large_tau, args.rich_c, args.line,
                    args.out)


if __name__ == '__main__':
    main()
