"""
Thesis overview diagrams (2026-11-22; replace fig_forward_model.py and fig_data_pipeline.py, whose boxes held so much text
that it printed too small). Rule (user): a pipeline figure is an overview of the flow, a few words per box. Both are drawn
at their printed width (6.3 in), so the text prints at about the body size.

  ch1_forward_model   Cosmic history and binary physics -> COMPAS / cosmic integration -> merger population.
  ch4_data_pipeline   COMPAS -> merging BBHs -> cosmic integration -> O4 detection -> training cells -> networks.

Usage:  python scripts/paper_figures/thesis_diagrams.py   (login node, seconds)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure

INPUT_COLOR = "#e8eef8"
STEP_COLOR = "#fbe3cf"
OUTPUT_COLOR = "#dff0dc"

apply_style()


def box(ax, x, y, width, height, title, subtitle, color):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=color, edgecolor="black", linewidth=0.9))
    if subtitle:
        ax.text(x + width / 2, y + height * 0.62, title, ha="center", va="center", fontsize=10.5)
        ax.text(x + width / 2, y + height * 0.30, subtitle, ha="center", va="center", fontsize=9)
    else:
        ax.text(x + width / 2, y + height / 2, title, ha="center", va="center", fontsize=10.5)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", linewidth=1.1, color="black",
                                                          shrinkA=0, shrinkB=0))


# ---- Chapter 1: the forward model ----
fig, ax = plt.subplots(figsize=(6.3, 2.3))
ax.set_xlim(0, 6.3)
ax.set_ylim(0, 2.3)
ax.axis("off")
w, h = 1.6, 0.7
box(ax, 0.05, 1.45, w, h, "Binary physics", "COMPAS settings", INPUT_COLOR)
box(ax, 0.05, 0.15, w, h, r"Cosmic history $\Lambda$", r"$S(Z,z)$", INPUT_COLOR)
box(ax, 2.35, 1.45, w, h, "COMPAS", "merging binaries", STEP_COLOR)
box(ax, 2.35, 0.15, w, h, "Cosmic integration", "merger rates", STEP_COLOR)
box(ax, 4.65, 0.8, w, h, "Merger population", r"$p(x\mid\Lambda)$", OUTPUT_COLOR)
arrow(ax, (0.05 + w + 0.03, 1.8), (2.35 - 0.03, 1.8))
arrow(ax, (0.05 + w + 0.03, 0.5), (2.35 - 0.03, 0.5))
arrow(ax, (2.35 + w / 2, 1.45 - 0.03), (2.35 + w / 2, 0.15 + h + 0.03))
# 2026-12-05 (user: flowchart arrows are right angles only): elbow instead of a diagonal
ax.plot([2.35 + w + 0.03, 4.65 + w / 2], [0.5, 0.5], color="black", linewidth=1.1)
arrow(ax, (4.65 + w / 2, 0.5), (4.65 + w / 2, 0.8 - 0.03))
save_figure(fig, "ch1_forward_model")

# ---- Chapter 4: the data pipeline ----
fig, ax = plt.subplots(figsize=(6.3, 1.9))
ax.set_xlim(0, 6.3)
ax.set_ylim(0, 1.9)
ax.axis("off")
w, h = 1.85, 0.68
steps = [
    (0.05, 1.15, "COMPAS", "7 physics models", STEP_COLOR),
    (2.22, 1.15, "Merging BBHs", "formation efficiencies", STEP_COLOR),
    (4.40, 1.15, "Cosmic integration", r"rates for each $\Lambda$", STEP_COLOR),
    (4.40, 0.07, "O4 detection", "detection probability", INPUT_COLOR),
    (2.22, 0.07, "Training cells", r"one per $(\Lambda, c, \phi)$", OUTPUT_COLOR),
    (0.05, 0.07, "Networks", "emulator, posterior", INPUT_COLOR),
]
for x, y, title, subtitle, color in steps:
    box(ax, x, y, w, h, title, subtitle, color)
arrow(ax, (0.05 + w + 0.03, 1.49), (2.22 - 0.03, 1.49))
arrow(ax, (2.22 + w + 0.03, 1.49), (4.40 - 0.03, 1.49))
arrow(ax, (4.40 + w / 2, 1.15 - 0.03), (4.40 + w / 2, 0.07 + h + 0.03))
arrow(ax, (4.40 - 0.03, 0.41), (2.22 + w + 0.03, 0.41))
arrow(ax, (2.22 - 0.03, 0.41), (0.05 + w + 0.03, 0.41))
save_figure(fig, "ch4_data_pipeline")


# ---- Chapter 5: emulator architecture (2026-11-23, user: ML chapters need architecture figures) ----
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.set_xlim(0, 6.3)
ax.set_ylim(0, 2.9)
ax.axis("off")
w, h = 1.45, 0.62
box(ax, 0.02, 2.15, w, h, r"Noisy event $x_t$", r"3 coordinates", INPUT_COLOR)
box(ax, 0.02, 1.15, w, h, r"Time $t$", "", INPUT_COLOR)
box(ax, 0.02, 0.15, w, h, r"$\Lambda$, $\phi$, channel", r"9 + 3 + 2 inputs", INPUT_COLOR)
box(ax, 1.67, 2.15, w, h, "Fourier features", "64 features", STEP_COLOR)
box(ax, 1.67, 1.15, w, h, "Time embedding", "8 frequencies", STEP_COLOR)
box(ax, 1.67, 0.15, w, h, "Context network", "3 layers, 256", STEP_COLOR)
box(ax, 3.32, 1.15, w, 1.62, "", "", STEP_COLOR)
ax.text(3.32 + w / 2, 2.45, "3 residual blocks", ha="center", va="center", fontsize=10.5)
ax.text(3.32 + w / 2, 2.08, "width 512", ha="center", va="center", fontsize=9)
ax.text(3.32 + w / 2, 1.70, "layer norm", ha="center", va="center", fontsize=9)
ax.text(3.32 + w / 2, 1.42, "FiLM scale and shift", ha="center", va="center", fontsize=9)
box(ax, 4.97, 1.65, 1.3, h, r"Velocity $v_\theta$", "3 outputs", OUTPUT_COLOR)
box(ax, 4.97, 0.15, 1.3, h, "ODE solver", r"noise $\to$ event", OUTPUT_COLOR)
arrow(ax, (0.02 + w + 0.03, 2.46), (1.67 - 0.03, 2.46))
arrow(ax, (0.02 + w + 0.03, 1.46), (1.67 - 0.03, 1.46))
arrow(ax, (0.02 + w + 0.03, 0.46), (1.67 - 0.03, 0.46))
arrow(ax, (1.67 + w + 0.03, 2.46), (3.32 - 0.03, 2.46))
arrow(ax, (1.67 + w + 0.03, 1.46), (3.32 - 0.03, 1.46))
arrow(ax, (1.67 + w + 0.03, 0.46), (3.32 - 0.03, 1.25))
arrow(ax, (3.32 + w + 0.03, 1.96), (4.97 - 0.03, 1.96))
arrow(ax, (4.97 + 0.65, 1.65 - 0.03), (4.97 + 0.65, 0.15 + h + 0.03))
save_figure(fig, "ch5_emulator_architecture")

# ---- Chapter 6: posterior network architecture ----
fig, ax = plt.subplots(figsize=(6.3, 1.9))
ax.set_xlim(0, 6.3)
ax.set_ylim(0, 1.9)
ax.axis("off")
w, h = 1.85, 0.68
steps = [
    (0.05, 1.15, r"Catalog of $N$ events", r"$(\mathcal{M}, q, z)$ each", INPUT_COLOR),
    (2.22, 1.15, "Set Transformer", "2 blocks, 4 heads, 128", STEP_COLOR),
    (4.40, 1.15, "Mean pooling", r"$+\ \log N$ embedding", STEP_COLOR),
    (4.40, 0.07, r"Summary $s(D)$", "128 numbers", STEP_COLOR),
    (2.22, 0.07, "Conditional RealNVP", "4 coupling layers", STEP_COLOR),
    (0.05, 0.07, r"Posterior over $\Lambda$", "inside the prior box", OUTPUT_COLOR),
]
for x, y, title, subtitle, color in steps:
    box(ax, x, y, w, h, title, subtitle, color)
arrow(ax, (0.05 + w + 0.03, 1.49), (2.22 - 0.03, 1.49))
arrow(ax, (2.22 + w + 0.03, 1.49), (4.40 - 0.03, 1.49))
arrow(ax, (4.40 + w / 2, 1.15 - 0.03), (4.40 + w / 2, 0.07 + h + 0.03))
arrow(ax, (4.40 - 0.03, 0.41), (2.22 + w + 0.03, 0.41))
arrow(ax, (2.22 - 0.03, 0.41), (0.05 + w + 0.03, 0.41))
save_figure(fig, "ch6_posterior_architecture")


# ---- Chapter 5: where the simulator, emulator and posterior network sit (2026-12-05) ----
# User (2026-12-05): a flowchart like deck slide 27 ("What if we could learn the simulator?") but more detailed,
# showing where the simulator, emulator and posterior come in, with the emulator's inputs and outputs.
POSTERIOR_COLOR = "#efe3f5"


def list_box(ax, x, y, width, height, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=color, edgecolor="black", linewidth=0.9))
    ax.text(x + width / 2, y + height - 0.25, title, ha="center", va="center", fontsize=10.5)
    for i, line in enumerate(lines):
        ax.text(x + 0.12, y + height - 0.62 - 0.36 * i, line, ha="left", va="center", fontsize=9)


def arrow_label(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5, style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))


def centered_box(ax, x, y, width, height, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=color, edgecolor="black", linewidth=0.9))
    n_rows = 1 + len(lines)
    top = y + height / 2 + 0.135 * (n_rows - 1)
    ax.text(x + width / 2, top, title, ha="center", va="center", fontsize=10.5)
    for i, line in enumerate(lines):
        ax.text(x + width / 2, top - 0.27 * (i + 1), line, ha="center", va="center", fontsize=9)


# 2026-12-05 redraw (user): right-angle arrows only, and the rate model shown.
def elbow(ax, points):
    """Arrow along horizontal and vertical segments through the given points; the head is on the last one."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs[:-1], ys[:-1], color="black", linewidth=1.1, solid_joinstyle="miter", solid_capstyle="projecting")
    arrow(ax, points[-2], points[-1])


def note(ax, x, y, text, ha="left"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=8.5, style="italic")


fig, ax = plt.subplots(figsize=(6.3, 5.0))
ax.set_xlim(0, 6.3)
ax.set_ylim(0, 5.0)
ax.axis("off")
side_w = 1.45
mid_x, mid_w = 1.9, 2.5
right_x = 6.25 - side_w
row_h = 0.78
sim_y, emu_y, rate_y = 4.15, 3.05, 1.95
low_y, low_h = 0.85, 0.75
gwtc_y, gwtc_h = 0.05, 0.5
list_box(ax, 0.05, rate_y, side_w, sim_y + row_h - rate_y, "Inputs",
         [r"cosmic history $\Lambda$ (9)", r"binary physics $\phi$ (3)", r"channel $c$: SMT, CE"], INPUT_COLOR)
list_box(ax, right_x, emu_y, side_w, sim_y + row_h - emu_y, "Detected mergers",
         [r"chirp mass $\mathcal{M}$", r"mass ratio $q$", r"redshift $z$"], OUTPUT_COLOR)
centered_box(ax, mid_x, sim_y, mid_w, row_h, "Simulator (Chapter 4)",
             ["COMPAS, cosmic integration,", "GWTC-5.0 detection probability"], STEP_COLOR)
centered_box(ax, mid_x, emu_y, mid_w, row_h, "Emulator (Chapter 5)",
             [r"Gaussian noise $\to$ ODE $\to$ event", r"velocity $v_\theta(x, t \mid \Lambda, \phi, c)$"], INPUT_COLOR)
centered_box(ax, mid_x, rate_y, mid_w, row_h, "Rate model (Chapter 5)", ["detected rate of each channel"], INPUT_COLOR)
# inputs feed all three; simulator and emulator return detected mergers
for y in (sim_y + row_h / 2, emu_y + row_h / 2, rate_y + row_h / 2):
    arrow(ax, (0.05 + side_w + 0.03, y), (mid_x - 0.03, y))
for y in (sim_y + row_h / 2, emu_y + row_h / 2):
    arrow(ax, (mid_x + mid_w + 0.03, y), (right_x - 0.03, y))
# the simulator's cells train the emulator
arrow(ax, (mid_x + mid_w / 2, sim_y - 0.03), (mid_x + mid_w / 2, emu_y + row_h + 0.03))
note(ax, mid_x + mid_w / 2 + 0.08, (sim_y + emu_y + row_h) / 2, "training cells")
# emulated events and the rate model make the catalogs
centered_box(ax, right_x, low_y, side_w, low_h, "Catalogs", [r"$N$ events,", "SMT/CE mix"], OUTPUT_COLOR)
mergers_x = right_x + side_w * 0.75
rate_x = right_x + side_w * 0.25
arrow(ax, (mergers_x, emu_y - 0.03), (mergers_x, low_y + low_h + 0.03))
note(ax, mergers_x + 0.06, emu_y - 0.35, "draw")
elbow(ax, [(mid_x + mid_w + 0.03, rate_y + row_h / 2), (rate_x, rate_y + row_h / 2), (rate_x, low_y + low_h + 0.03)])
# catalogs train the posterior network, which is applied to GWTC-5.0
centered_box(ax, mid_x, low_y, mid_w, low_h, "Posterior network (Chapter 6)", ["Set Transformer + RealNVP"], POSTERIOR_COLOR)
centered_box(ax, 0.05, low_y, side_w, low_h, "Posterior", [r"$p(\Lambda \mid D)$"], POSTERIOR_COLOR)
centered_box(ax, mid_x, gwtc_y, mid_w, gwtc_h, "GWTC-5.0", ["observed catalog $D$"], OUTPUT_COLOR)
arrow(ax, (right_x - 0.03, low_y + low_h / 2), (mid_x + mid_w + 0.03, low_y + low_h / 2))
note(ax, (right_x + mid_x + mid_w) / 2, low_y + low_h / 2 + 0.14, "train", ha="center")
arrow(ax, (mid_x - 0.03, low_y + low_h / 2), (0.05 + side_w + 0.03, low_y + low_h / 2))
arrow(ax, (mid_x + mid_w / 2, gwtc_y + gwtc_h + 0.03), (mid_x + mid_w / 2, low_y - 0.03))
note(ax, mid_x + mid_w / 2 + 0.08, (gwtc_y + gwtc_h + low_y) / 2, "apply")
save_figure(fig, "ch5_pipeline")
