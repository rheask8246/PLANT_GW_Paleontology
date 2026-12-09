"""
Node-and-connection diagrams of the two networks (2026-12-04, user: "an architecture plot that actually shows
representative neurons connected" for Chapters 5 and 6). They replace the block diagrams ch5_emulator_architecture and
ch6_posterior_architecture of thesis_diagrams.py.

Each layer is drawn as a column of a few representative neurons, with its true width written under it.
Layer sizes are taken from the code:
  emulator   models/cfm_emulator.py  EdgeVectorFieldNet (hidden 512, 3 residual FiLM blocks, 64 Fourier features,
             8 time frequencies) and EventEncoder (3 linear layers, context 256)
  posterior  models/posterior_network_lite.py  SetTransformerEncoder (2 blocks, 4 heads, width 128), mean pooling,
             log N embedding, ConditionalRealNVP (4 coupling layers, s and t networks of 3 layers of 64)

  ch5_emulator_network    the velocity network of the emulator and its conditioning branch
  ch6_posterior_network   the Set Transformer summary and the conditional RealNVP flow

Usage:  python scripts/paper_figures/thesis_network_diagrams.py   (login node, seconds)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure

INPUT_COLOR = "#c9d8f0"
HIDDEN_COLOR = "#f6c9a3"
OUTPUT_COLOR = "#bfe3b8"
FIXED_COLOR = "#e0e0e0"
EDGE_COLOR = "#9a9a9a"
RADIUS = 0.055

apply_style()


def layer(ax, x, y_center, n_nodes, spacing, color, dots=False):
    """Draw a column of neurons and return their positions. With dots, a vertical ellipsis marks hidden neurons."""
    gap = spacing if dots else 0.0
    height = (n_nodes - 1) * spacing + gap
    y_top = y_center + height / 2
    positions = []
    for i in range(n_nodes):
        y = y_top - i * spacing
        if dots and i >= n_nodes // 2:
            y = y - gap
        positions.append((x, y))
        ax.add_patch(Circle((x, y), RADIUS, facecolor=color, edgecolor="black", linewidth=0.6, zorder=3))
    if dots:
        y_dots = y_top - (n_nodes // 2) * spacing + spacing / 2 - gap / 2
        ax.text(x, y_dots, r"$\vdots$", ha="center", va="center", fontsize=8, zorder=3)
    return positions


def connect(ax, from_nodes, to_nodes, alpha=0.45):
    """Draw every connection between two columns (a dense layer)."""
    for x1, y1 in from_nodes:
        for x2, y2 in to_nodes:
            ax.plot([x1, x2], [y1, y2], color=EDGE_COLOR, linewidth=0.35, alpha=alpha, zorder=1)


def arrow(ax, start, end, color="black", style="-|>", connection="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=8, linewidth=0.9, color=color,
                                 connectionstyle=connection, shrinkA=0, shrinkB=0, zorder=2))


def label(ax, x, y, text, size=8):
    ax.text(x, y, text, ha="center", va="top", fontsize=size)


# ---------------------------------------------------------------- Chapter 5: emulator ----
fig, ax = plt.subplots(figsize=(6.3, 3.7))
ax.set_xlim(0, 6.3)
ax.set_ylim(0, 3.7)
ax.set_aspect("equal")
ax.axis("off")

top = 2.55          # center of the velocity network
bottom = 0.75       # center of the conditioning branch
spacing = 0.15

# Velocity network: event -> Fourier features -> input layer -> 3 residual blocks -> velocity
event = layer(ax, 0.25, top, 3, spacing, INPUT_COLOR)
label(ax, 0.25, top - 0.35, "noisy event\n" + r"$x_t$ (3)")

fourier = layer(ax, 0.8, top, 6, spacing, HIDDEN_COLOR, dots=True)
connect(ax, event, fourier)
label(ax, 0.8, top - 0.62, "Fourier\nfeatures\n(128)")

hidden = layer(ax, 1.35, top, 6, spacing, HIDDEN_COLOR, dots=True)
connect(ax, fourier, hidden)
label(ax, 1.35, top - 0.62, "input\nlayer\n(512)")

# Each residual block: layer norm, FiLM scale and shift, two linear layers of 512, and a skip connection that adds
# the block input to the block output.
film_targets = []
block_start = hidden
for block in range(3):
    x_first = 1.35 + 0.5 + block * 1.0
    x_second = x_first + 0.5
    first = layer(ax, x_first, top, 6, spacing, HIDDEN_COLOR, dots=True)
    second = layer(ax, x_second, top, 6, spacing, HIDDEN_COLOR, dots=True)
    connect(ax, block_start, first)
    connect(ax, first, second)
    # 2026-12-05 (user: arrows and lines did not line up): the skip arc now starts on the top neuron of the block
    # input and ends on the top neuron of the block output, and each FiLM arrow ends on the bottom neuron of the
    # block's first layer.
    arc_start = (block_start[0][0], block_start[0][1] + RADIUS)
    arc_end = (second[0][0], second[0][1] + RADIUS)
    arrow(ax, arc_start, arc_end, connection="arc3,rad=-0.35")
    ax.text((block_start[0][0] + x_second) / 2, top + 0.85, f"block {block + 1}", ha="center", va="center",
            fontsize=8)
    film_targets.append((x_first, first[-1][1] - RADIUS))
    block_start = second

ax.text(3.35, top + 1.08, "3 residual blocks of 2 layers of 512 (each arc adds the block input to its output)", ha="center",
        va="center", fontsize=8)
velocity = layer(ax, 5.4, top, 3, spacing, OUTPUT_COLOR)
connect(ax, block_start, velocity)
label(ax, 5.4, top - 0.35, "velocity\n" + r"$v_\theta$ (3)")

# Conditioning branch: (Lambda, phi, channel) -> context network; time -> sinusoidal embedding; both -> condition
inputs = layer(ax, 0.25, bottom, 6, spacing, INPUT_COLOR, dots=True)
label(ax, 0.25, bottom - 0.62, r"$\Lambda$, $\phi$," + "\nchannel\n(9 + 3 + 2)")

context = inputs
for i, x in enumerate([0.8, 1.25, 1.7]):
    column = layer(ax, x, bottom, 6, spacing, HIDDEN_COLOR, dots=True)
    connect(ax, context, column)
    context = column
label(ax, 1.25, bottom - 0.62, "context network\n(3 layers of 256)")

time = layer(ax, 2.3, bottom + 0.35, 1, spacing, INPUT_COLOR)
label(ax, 2.55, bottom + 0.48, r"time $t$", size=7.5)
time_embedding = layer(ax, 2.3, bottom - 0.2, 4, spacing, HIDDEN_COLOR)
connect(ax, time, time_embedding)
label(ax, 2.3, bottom - 0.62, "time\nembedding\n(16)")

condition_1 = layer(ax, 2.95, bottom, 6, spacing, HIDDEN_COLOR, dots=True)
connect(ax, context, condition_1)
connect(ax, time_embedding, condition_1)
condition_2 = layer(ax, 3.4, bottom, 6, spacing, HIDDEN_COLOR, dots=True)
connect(ax, condition_1, condition_2)
label(ax, 3.18, bottom - 0.62, "conditioning\n(2 layers of 512)")

# FiLM: the conditioning vector sets a scale and shift for the first layer of every residual block
bus_y = bottom + 0.8
ax.plot([film_targets[0][0], film_targets[-1][0]], [bus_y, bus_y], color="#c0392b", linewidth=1.0, zorder=2)
ax.plot([3.4, 3.4], [condition_2[0][1] + RADIUS, bus_y], color="#c0392b", linewidth=1.0, zorder=2)
for x, y_end in film_targets:
    arrow(ax, (x, bus_y), (x, y_end), color="#c0392b")
ax.text(4.0, bus_y - 0.12, "FiLM: scale and shift\nfor every residual block", ha="left", va="top", fontsize=7.5,
        color="#c0392b")

save_figure(fig, "ch5_emulator_network")


# ---------------------------------------------------------------- Chapter 6: posterior network ----
fig, ax = plt.subplots(figsize=(6.3, 3.3))
ax.set_xlim(0, 6.3)
ax.set_ylim(-0.2, 3.1)
ax.set_aspect("equal")
ax.axis("off")

center = 1.7
event_spacing = 0.3

# Set Transformer: each event is a column entry; self-attention connects every event to every other event
events = layer(ax, 0.25, center, 5, event_spacing, INPUT_COLOR, dots=True)
label(ax, 0.25, center - 0.95, "catalog:\n" + r"$N$ events" + "\n" + r"$(\mathcal{M}, q, z)$")

projected = layer(ax, 0.9, center, 5, event_spacing, HIDDEN_COLOR, dots=True)
for (x1, y1), (x2, y2) in zip(events, projected):
    ax.plot([x1, x2], [y1, y2], color=EDGE_COLOR, linewidth=0.7, zorder=1)
label(ax, 0.9, center - 0.95, "embedded\nevents\n(128)")

attention_1 = layer(ax, 1.5, center, 5, event_spacing, HIDDEN_COLOR, dots=True)
connect(ax, projected, attention_1, alpha=0.7)
attention_2 = layer(ax, 2.1, center, 5, event_spacing, HIDDEN_COLOR, dots=True)
connect(ax, attention_1, attention_2, alpha=0.7)
label(ax, 1.8, center - 0.95, "2 self-attention\nblocks, 4 heads\n(128 per event)")

# Mean pooling and the catalog-size embedding give the summary
summary = layer(ax, 2.7, center, 6, 0.15, OUTPUT_COLOR, dots=True)
for x1, y1 in attention_2:
    ax.plot([x1, summary[0][0]], [y1, center], color=EDGE_COLOR, linewidth=0.7, zorder=1)
size_node = layer(ax, 2.7, center - 1.15, 1, 0.15, INPUT_COLOR)
arrow(ax, (2.7, center - 1.15 + RADIUS), (2.7, summary[-1][1] - RADIUS))
ax.text(2.82, center - 1.15, r"$\log N$", ha="left", va="center", fontsize=7.5)
label(ax, 2.75, center - 1.3, r"summary $s$" + "\n(128)")
ax.text(2.45, center + 0.62, "mean\npool", ha="center", va="bottom", fontsize=7.5)

# Conditional RealNVP: base sample -> 4 coupling layers -> cosmic-history parameters
flow_x = [3.45, 4.1, 4.75, 5.4, 6.05]
flow_spacing = 0.17
columns = []
for i, x in enumerate(flow_x):
    if i == 0:
        color = INPUT_COLOR
    elif i == len(flow_x) - 1:
        color = OUTPUT_COLOR
    else:
        color = HIDDEN_COLOR
    columns.append(layer(ax, x, center, 9, flow_spacing, color))

for i in range(4):
    left = columns[i]
    right = columns[i + 1]
    # alternate which half is held fixed (4 or 5 of the 9 parameters)
    if i % 2 == 0:
        fixed = list(range(0, 4))
    else:
        fixed = list(range(4, 9))
    changed = [k for k in range(9) if k not in fixed]
    for k in fixed:
        ax.plot([left[k][0], right[k][0]], [left[k][1], right[k][1]], color="black", linewidth=0.6, zorder=1)
    connect(ax, [left[k] for k in fixed], [right[k] for k in changed], alpha=0.6)
    # gray the fixed neurons of the output column of this coupling layer
    if i == 3:
        continue
    for k in fixed:
        ax.add_patch(Circle(right[k], RADIUS, facecolor=FIXED_COLOR, edgecolor="black", linewidth=0.6, zorder=4))

# the summary conditions every coupling layer
bus_y = center + 1.0
ax.plot([2.7, (flow_x[3] + flow_x[4]) / 2], [bus_y, bus_y], color="#c0392b", linewidth=1.0, zorder=2)
ax.plot([2.7, 2.7], [summary[0][1] + RADIUS, bus_y], color="#c0392b", linewidth=1.0, zorder=2)
for i in range(4):
    x_mid = (flow_x[i] + flow_x[i + 1]) / 2
    arrow(ax, (x_mid, bus_y), (x_mid, columns[0][0][1] + 0.1), color="#c0392b")
ax.text(4.4, bus_y + 0.08, r"$s$ conditions every coupling layer (scale and shift networks, 3 layers of 64)",
        ha="center", va="bottom", fontsize=7.5, color="#c0392b")

label(ax, flow_x[0], center - 0.95, "base\nsample (9)")
label(ax, 4.75, center - 0.95, "4 coupling layers\ngray: held fixed")
label(ax, flow_x[-1], center - 0.95, "posterior\n" + r"sample $\Lambda$ (9)")

save_figure(fig, "ch6_posterior_network")
