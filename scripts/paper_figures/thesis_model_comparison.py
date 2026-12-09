"""
Thesis version of the talk's model-comparison figure (deck slide "Which Generative Model?", 2026-12-05).
User (2026-12-05): add the slide-33 plot to the thesis to show why flow matching was chosen.

Same code and inputs as aps_dgrav_talk/scripts/talk_model_comparison.py (card in docs/emulator_kl_wasserstein_2026-10-14.md,
"E5_vs_baselines"): v3 data (intrinsic, the development data set), cfm_v3_E5.pt, diffusion_v3.pt, naive_bayes_v3.pt.
Only the plotting function is replaced, with the thesis style. The curves are also written to a CSV.

Run from PLANT_GW_Paleontology on a compute node (about 4 minutes):
  PLANT_ML_DATA_DIR=data/v3 srun -A sdp153 -p debug -N1 -n1 -c8 --mem=32G -t 00:15:00 \
      .venv311/bin/python -u scripts/paper_figures/thesis_model_comparison.py
"""
import csv
import importlib.util
import sys

sys.path[:0] = [".", "scripts", "scripts/analysis", "scripts/paper_figures"]
spec = importlib.util.spec_from_file_location("compare", "scripts/analysis/04d_split_observable_model_compare.py")
compare = importlib.util.module_from_spec(spec)
sys.modules["compare"] = compare
spec.loader.exec_module(compare)

from thesis_style import apply_style, save_figure

NAMES = {"mchirp": r"Chirp mass $\mathcal{M}$ ($M_\odot$)", "q": r"Mass ratio $q$", "z": r"Redshift $z$"}
LABELS = {"truth": "Simulator", "cfm": "Flow matching", "diffusion": "Diffusion", "naive_bayes": "Naive Bayes"}
COLORS = {"truth": "black", "cfm": "#2a78d6", "diffusion": "#eb6834", "naive_bayes": "#3a9e5f"}
STYLES = {"train": "-", "val": "--", "test": ":"}
SPLIT_NAMES = {"train": "Training", "val": "Validation", "test": "Test"}


def plot(split_catalogs, out_path, *, splits, series, **unused):
    plt, gaussian_kde = compare._ensure_plotting()
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), layout="constrained")
    rows = []
    for ax, obs in zip(axes, ["mchirp", "q", "z"]):
        all_truth = compare.np.concatenate([split_catalogs[s]["truth"][obs].values for s in splits])
        x = compare._density_eval_grid(obs, all_truth)
        for split in splits:
            for key, _, _ in series:
                density = gaussian_kde(split_catalogs[split][key][obs].values)(x)
                ax.plot(x, density, color=COLORS[key], lw=1.4 if key == "truth" else 1.1, ls=STYLES[split])
                for xi, di in zip(x, density):
                    rows.append([obs, split, key, float(xi), float(di)])
        ax.set_xlabel(NAMES[obs])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Probability density")
    handles = [plt.Line2D([], [], color=COLORS[k], lw=2, label=LABELS[k]) for k, _, _ in series]
    handles += [plt.Line2D([], [], color="0.4", lw=1.2, ls=STYLES[s], label=SPLIT_NAMES[s]) for s in splits]
    fig.legend(handles=handles, loc="outside right center", fontsize=8)
    save_figure(fig, "app_model_comparison")
    with open("plots/thesis/app_model_comparison.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["observable", "split", "model", "x", "density"])
        writer.writerows(rows)


compare._plot_density_collated = plot
sys.argv = ["04d"] + ("--plot-set collated-density --models naive_bayes,cfm,diffusion --cfm-checkpoint checkpoints/cfm_v3_E5.pt "
                      "--diffusion-checkpoint checkpoints/diffusion_v3.pt --nb-checkpoint checkpoints/naive_bayes_v3.pt "
                      "--encode-split-linestyles --run-tag thesis_model_comparison").split()
compare.main()
