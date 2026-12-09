"""
Shared style for the paper figures (2026-11-11).

- Sizes for a two-column journal: one column 3.4 in, full width 7.1 in.
- Serif text at 8-9 pt, thin axes, no titles inside figures (captions carry them), panel letters (a), (b), ...
- One fixed meaning per colour across every figure:
    simulator  black      #0b0b0b
    emulator   blue       #2a78d6
    noise floor (simulator half A vs half B)  orange  #eb6834
  Channels (SMT, CE) are shown in separate panels, not by colour.
- Every figure is saved as PDF (vector, for the paper) and PNG (300 dpi, for the review doc).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIMULATOR = "#0b0b0b"
EMULATOR = "#2a78d6"
FLOOR = "#eb6834"
GREY = "#8a8980"
LIGHT = "#d9d8d3"
ONE_COLUMN = 3.4
TWO_COLUMN = 7.1
OUT = "plots/paper"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "lines.linewidth": 1.0,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def panel_letter(ax, letter, x=0.03, y=0.95):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=8)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.pdf", "and .png")
