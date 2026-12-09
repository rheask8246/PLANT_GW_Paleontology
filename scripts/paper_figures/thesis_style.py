"""
Shared, paper-ready style for the thesis figures (2026-11-22).

Rule (user, 2026-11-22): one figure makes one point; at most two panels, and only when both show the same comparison.
Labels use LaTeX-style math (matplotlib mathtext with STIX, which matches the thesis's Times text), sentence-case axis labels with units.

Usage in a figure script:
    from thesis_style import apply_style, save_figure, SINGLE, DOUBLE, COLORS
    apply_style()
    fig, ax = plt.subplots(figsize=SINGLE)
    ...
    save_figure(fig, "ch4_yield_metallicity")     # writes plots/thesis/<name>.pdf/.png and thesis/figures/<name>.pdf
"""
import shutil
from pathlib import Path

import matplotlib.pyplot as plt

# Figure sizes in inches: one column of the thesis text (about 6.3 in wide) and half of it.
SINGLE = (4.8, 3.4)
WIDE = (6.3, 3.4)
DOUBLE = (6.3, 3.0)      # two panels side by side, same comparison

COLORS = {
    "SMT": "#2a78d6",
    "CE": "#eb6834",
    "simulator": "black",
    "emulator": "#2a78d6",
    "van Son": "#c0392b",
    "floor": "#999999",
}

THESIS_FIGURES = Path("/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/thesis/figures")
OUTPUT = Path("plots/thesis")


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],   # 2026-11-22: Times-like, matches the thesis text (newtx)
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,                               # TrueType in the PDF, not Type 3
        "ps.fonttype": 42,
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def save_figure(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.pdf")
    fig.savefig(OUTPUT / f"{name}.png", dpi=200)
    shutil.copy(OUTPUT / f"{name}.pdf", THESIS_FIGURES / f"{name}.pdf")
    plt.close(fig)
    print("saved", OUTPUT / f"{name}.pdf", "and copied to the thesis figures")
