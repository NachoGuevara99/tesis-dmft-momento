import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STYLE = {'font.size': 7, 'axes.labelsize': 8,
         'xtick.labelsize': 6, 'ytick.labelsize': 6,
         'legend.fontsize': 6, 'legend.handlelength': 1.6,
         'legend.borderpad': 0.3, 'legend.labelspacing': 0.2,
         'lines.linewidth': 1.0, 'axes.linewidth': 0.6,
         'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
         'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
         'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
         'axes.grid': False, 'pdf.fonttype': 42}
plt.rcParams.update(STYLE)

KERNEL_CMAP = 'coolwarm'
LAYER_COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
TOP, BOTTOM = 0.12, 0.36
LEFT_CURVE, RIGHT = 0.40, 0.04
LEFT_MAP, ROW_GAP = 0.24, 0.06


def curve_axes(fig):
    """Axes of a curve panel, with the margins shared by all panels.

    Args:
        fig: matplotlib figure.
    Returns:
        axes.
    """
    W, H = fig.get_size_inches()
    return fig.add_axes([LEFT_CURVE / W, BOTTOM / H, (W - LEFT_CURVE - RIGHT) / W, (H - TOP - BOTTOM) / H])


def save(fig, path, dpi=150):
    """Save a figure as png and as pdf.

    Args:
        fig: matplotlib figure.
        path: path of the png; the pdf gets the same name.
        dpi: resolution of the png.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for p in (path, os.path.splitext(path)[0] + '.pdf'):
        if os.path.exists(p):
            os.remove(p)
        fig.savefig(p, dpi=dpi)
