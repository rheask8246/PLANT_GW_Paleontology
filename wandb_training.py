"""Weights & Biases helpers for CFM, diffusion, and posterior training."""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Literal, Mapping, Optional

import numpy as np

EmulatorKind = Literal["cfm", "diffusion"]
WandbKind = Literal["cfm", "diffusion", "posterior"]

WANDB_CFM_PROJECT = "plant-gw-cfm"
WANDB_DIFFUSION_PROJECT = "plant-gw-diffusion"
WANDB_POSTERIOR_PROJECT = "plant-gw-posterior"

# Fixed screening budgets (see config/wandb/*_bayes.yaml).
SWEEP_STEPS = 2000
SWEEP_POSTERIOR_EPOCHS = 40

OBSERVABLES = ("mchirp", "q", "z")


@dataclass(frozen=True)
class SweepTrainingProfile:
    """Lightweight training settings when launched from a W&B sweep agent.

    Quality (KL / Wasserstein) is the screening objective for choosing a
    checkpoint to fine-tune; val/loss remains a cheap training proxy curve.
    """

    val_interval: int = 50
    quality_interval: int = 100  # enough points for Hyperband + readable KL curves
    quality_catalog_size: int = 256
    log_quality_metrics: bool = True
    save_intermediate_ckpt: bool = False
    upload_checkpoint_artifact: bool = False
    run_smoke_checks: bool = False
    vf_anim: bool = False  # opt-in only; enable with --vf-anim


@dataclass(frozen=True)
class FullTrainingProfile:
    """Default training settings for standalone / full runs."""

    val_interval: int = 50
    # 2026-11-23: was 50 (three 1,000-event ODE catalogs every 50 steps); 1000 still gives 400 points over 400k steps
    quality_interval: int = 1000
    quality_catalog_size: int = 1000
    log_quality_metrics: bool = True
    save_intermediate_ckpt: bool = True
    # 2026-11-23: was every val step (50), i.e. 8,000 files of 15 MB per run on Lustre
    intermediate_ckpt_interval: int = 10000
    upload_checkpoint_artifact: bool = True
    run_smoke_checks: bool = True
    vf_anim: bool = False  # opt-in only; enable with --vf-anim


TrainingProfile = SweepTrainingProfile | FullTrainingProfile


def is_sweep_run(wandb_run=None) -> bool:
    if os.environ.get("WANDB_SWEEP_ID"):
        return True
    if wandb_run is not None and getattr(wandb_run, "sweep_id", None):
        return True
    return False


def training_profile(wandb_run=None) -> TrainingProfile:
    if is_sweep_run(wandb_run):
        return SweepTrainingProfile()
    return FullTrainingProfile()


def should_stop_training(wandb_run) -> bool:
    """Return True if the W&B sweep/run requested an early stop."""
    if wandb_run is None:
        return False
    # wandb < 0.28 exposed Run.should_stop(); newer versions use RunStopChecker
    # (KeyboardInterrupt) instead — see wandb.sdk.lib.run_stopping.
    check = getattr(wandb_run, "should_stop", None)
    if callable(check):
        return bool(check())
    return False


def histogram_kl(
    x_true: np.ndarray,
    x_model: np.ndarray,
    *,
    bins: int = 60,
    eps: float = 1e-12,
) -> float:
    """Discrete KL(true || model) on matched histogram bins."""
    xt = np.asarray(x_true, dtype=np.float64)
    xm = np.asarray(x_model, dtype=np.float64)
    xt = xt[np.isfinite(xt)]
    xm = xm[np.isfinite(xm)]
    if xt.size == 0 or xm.size == 0:
        return float("nan")

    lo = float(min(np.min(xt), np.min(xm)))
    hi = float(max(np.max(xt), np.max(xm)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return 0.0

    h_t, edges = np.histogram(xt, bins=int(bins), range=(lo, hi), density=False)
    h_m, _ = np.histogram(xm, bins=edges, density=False)
    p = h_t.astype(np.float64) + float(eps)
    q = h_m.astype(np.float64) + float(eps)
    p = p / np.sum(p)
    q = q / np.sum(q)
    return float(np.sum(p * (np.log(p) - np.log(q))))


def wasserstein_1d(x_true: np.ndarray, x_model: np.ndarray) -> float:
    """1D Wasserstein distance between empirical samples."""
    xt = np.asarray(x_true, dtype=np.float64)
    xm = np.asarray(x_model, dtype=np.float64)
    xt = xt[np.isfinite(xt)]
    xm = xm[np.isfinite(xm)]
    if xt.size == 0 or xm.size == 0:
        return float("nan")
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(xt, xm))


def catalog_quality_metrics(
    true_xyz: np.ndarray,
    catalog_df,
    *,
    bins: int = 60,
) -> Dict[str, float]:
    """KL and Wasserstein per observable plus run-level means."""
    true_xyz = np.asarray(true_xyz, dtype=np.float64)
    kl_vals: list[float] = []
    w_vals: list[float] = []
    out: Dict[str, float] = {}
    for i, name in enumerate(OBSERVABLES):
        kl = histogram_kl(true_xyz[:, i], catalog_df[name].values, bins=bins)
        wdist = wasserstein_1d(true_xyz[:, i], catalog_df[name].values)
        kl_vals.append(kl)
        w_vals.append(wdist)
        # Legacy keys used in earlier runs / analysis scripts.
        out[f"val/{name}_kl"] = kl
        if name == "mchirp":
            out["val/mchirp_kl"] = kl
        elif name == "q":
            out["val/q_kl"] = kl
        else:
            out["val/z_kl"] = kl
        out[f"val/wasserstein_{name}"] = wdist
    out["val/kl_mean"] = float(np.nanmean(kl_vals))
    out["val/wasserstein_mean"] = float(np.nanmean(w_vals))
    return out


def configure_wandb_metrics(run=None) -> None:
    """Group train/val scalars under a shared trainer step axis in W&B charts.

    Prefer ``run.define_metric`` when a Run handle is available — calling the
    module-level ``wandb.define_metric`` before an active run raises and was
    wiping entire sweep agents.
    """
    import wandb

    define = run.define_metric if run is not None and hasattr(run, "define_metric") else wandb.define_metric
    define("trainer/step")
    define("train/*", step_metric="trainer/step")
    define("val/*", step_metric="trainer/step")
    define("quality/*", step_metric="trainer/step")
    define("sample/*", step_metric="trainer/step")
    define("anim/*", step_metric="trainer/step")
    # Explicit aliases help the W&B UI default charts / sweep parallel coords.
    define("val/kl_mean", step_metric="trainer/step", summary="min")
    define("val/wasserstein_mean", step_metric="trainer/step", summary="min")
    define("val/loss", step_metric="trainer/step", summary="min")
    define("train/loss_smooth", step_metric="trainer/step", summary="min")
    # Posterior network (epoch-indexed NLL).
    define("trainer/epoch")
    define("train/nll", step_metric="trainer/epoch", summary="min")
    define("val/nll", step_metric="trainer/epoch", summary="min")


class LossSmoother:
    """Exponential moving average for noisy per-step training losses."""

    def __init__(self, beta: float = 0.98):
        self.beta = float(beta)
        self._value: Optional[float] = None

    def update(self, x: float) -> float:
        x = float(x)
        if self._value is None:
            self._value = x
        else:
            self._value = self.beta * self._value + (1.0 - self.beta) * x
        return self._value

    @property
    def value(self) -> Optional[float]:
        return self._value


def selection_summary(
    *,
    val_losses: list,
    quality_logs: list,
    train_loss_final: Optional[float],
    stopped_early: bool,
    steps_completed: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build W&B summary fields for picking a sweep winner to fine-tune.

    Sweep YAMLs optimize ``val/kl_mean`` — that summary key is set to the
    **best** (min) KL over training so the leaderboard matches science intent.
    Final-step values are stored under ``*_final`` aliases.
    """
    out: Dict[str, Any] = {
        "train/loss_final": train_loss_final,
        "stopped_early": stopped_early,
        "steps_completed": steps_completed,
    }
    if val_losses:
        # val_losses: list[(step, loss)]
        best_step, best_val = min(val_losses, key=lambda t: t[1])
        out["val/loss_final"] = float(val_losses[-1][1])
        out["val/loss"] = float(best_val)  # summary="min" / secondary ranking
        out["val/loss_best"] = float(best_val)
        out["val/loss_best_step"] = int(best_step)
    if quality_logs:
        # quality_logs: list[(step, metrics_dict)]
        best_q_step, best_q = min(
            quality_logs,
            key=lambda t: float(t[1].get("val/kl_mean", float("inf"))),
        )
        last_q = quality_logs[-1][1]
        best_kl = float(best_q.get("val/kl_mean", float("nan")))
        # Optimized sweep metric key MUST be best-over-run, not last step.
        out["val/kl_mean"] = best_kl
        out["val/kl_mean_final"] = float(last_q.get("val/kl_mean", float("nan")))
        out["val/wasserstein_mean"] = float(best_q.get("val/wasserstein_mean", float("nan")))
        out["val/wasserstein_mean_final"] = float(last_q.get("val/wasserstein_mean", float("nan")))
        out["val/mchirp_kl"] = float(best_q.get("val/mchirp_kl", float("nan")))
        out["val/q_kl"] = float(best_q.get("val/q_kl", float("nan")))
        out["val/z_kl"] = float(best_q.get("val/z_kl", float("nan")))
        out["val/kl_mean_best"] = best_kl
        out["val/kl_mean_best_step"] = int(best_q_step)
        out["val/wasserstein_mean_best"] = out["val/wasserstein_mean"]
        out["selection/kl_mean_best"] = best_kl
        out["selection/wasserstein_mean_at_best_kl"] = out["val/wasserstein_mean_best"]
        out["selection/val_loss_at_best_kl"] = None
        if val_losses:
            prior = [t for t in val_losses if t[0] <= best_q_step]
            if prior:
                out["selection/val_loss_at_best_kl"] = float(prior[-1][1])
    if extra:
        out.update(extra)
    return out


def run_scoped_log_path(work_dir, basename: str, wandb_run=None):
    """Avoid sweep trials overwriting each other's local KL / metrics JSON."""
    from pathlib import Path

    logs_dir = Path(work_dir) / "test" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = getattr(wandb_run, "id", None) if wandb_run is not None else None
    if run_id:
        stem, ext = basename.rsplit(".", 1) if "." in basename else (basename, "json")
        return logs_dir / f"{stem}_{run_id}.{ext}"
    return logs_dir / basename


AblationPreset = Literal["baseline", "paper", "full"]


@dataclass(frozen=True)
class CFMAblationConfig:
    """Flag-driven algorithmic ablations for the CFM emulator.

    ``empty_cell_prior`` is always True (bugfix, not an ablation).
    Presets: baseline (legendary-sweep-26 defaults), paper (high-value ON),
    full (incl. MoE / heavy-tail / set gen).
    """

    empty_cell_prior: bool = True
    density_cond: bool = True
    sparsity_curriculum: bool = True
    tail_weighted_loss: bool = False
    tail_alpha: float = 0.5
    set_context: bool = False
    set_context_k: int = 32
    adaptive_sigma: bool = False
    adaptive_sigma0: float = 0.1
    heavy_tailed_prior: bool = False
    heavy_tailed_df: float = 5.0
    moe_vfield: bool = False
    moe_experts: int = 4
    moe_load_balance_coef: float = 0.01  # Shazeer et al. 2017 importance loss; found 2026-09-22 the gate collapses to one expert without this
    set_generation: bool = False
    unbalanced_ot: bool = False
    unbalanced_ot_reg: float = 1.0  # stress-tested stable value (see _UnbalancedOTFlowMatcher docstring); 0.05-0.1 silently destabilizes on real data
    unbalanced_ot_reg_m: float = 1.0
    adaptive_unbalanced_ot: bool = False
    adaptive_ot_tail_frac_threshold: float = 0.15
    adaptive_ot_reg_m_low: float = 15.0
    adaptive_ot_reg_m_high: float = 100.0
    contrastive_flow_matching: bool = False
    contrastive_lambda: float = 0.05
    metallicity_aux_target: bool = False  # 2026-09-22: train on (mchirp,q,z,log_metallicity), drop 4th dim at inference
    preset: AblationPreset = "baseline"

    @classmethod
    def baseline(cls) -> "CFMAblationConfig":
        """Default CFM ablation = legendary-sweep-26 (plant-gw-cfm / 9l3bhhrq)."""
        return cls(
            empty_cell_prior=True,
            density_cond=True,
            sparsity_curriculum=True,
            tail_weighted_loss=False,
            tail_alpha=0.5,
            set_context=False,
            set_context_k=32,
            adaptive_sigma=False,
            adaptive_sigma0=0.1,
            heavy_tailed_prior=False,
            heavy_tailed_df=5.0,
            moe_vfield=False,
            moe_experts=4,
            set_generation=False,
            preset="baseline",
        )

    @classmethod
    def paper(cls) -> "CFMAblationConfig":
        return cls(
            empty_cell_prior=True,
            density_cond=True,
            sparsity_curriculum=True,
            tail_weighted_loss=True,
            tail_alpha=0.5,
            set_context=True,
            set_context_k=32,
            adaptive_sigma=True,
            adaptive_sigma0=0.1,
            heavy_tailed_prior=False,
            moe_vfield=False,
            set_generation=False,
            preset="paper",
        )

    @classmethod
    def full(cls) -> "CFMAblationConfig":
        return cls(
            empty_cell_prior=True,
            density_cond=True,
            sparsity_curriculum=True,
            tail_weighted_loss=True,
            tail_alpha=0.5,
            set_context=True,
            set_context_k=32,
            adaptive_sigma=True,
            adaptive_sigma0=0.1,
            heavy_tailed_prior=True,
            heavy_tailed_df=5.0,
            moe_vfield=True,
            moe_experts=4,
            set_generation=True,
            preset="full",
        )

    @classmethod
    def from_preset(cls, name: str) -> "CFMAblationConfig":
        key = str(name).strip().lower()
        if key == "paper":
            return cls.paper()
        if key == "full":
            return cls.full()
        return cls.baseline()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def ablation_from_mapping(
    mapping: Mapping[str, Any],
    defaults: Optional[CFMAblationConfig] = None,
) -> CFMAblationConfig:
    """Merge CLI / wandb.config into CFMAblationConfig (preset first, then overrides)."""
    preset_name = mapping.get("preset") or mapping.get("ablation_preset") or "baseline"
    if defaults is not None and "preset" not in mapping and "ablation_preset" not in mapping:
        base = defaults
    else:
        base = CFMAblationConfig.from_preset(str(preset_name))
    data = base.to_dict()
    key_map = {
        "empty_cell_prior": ("empty_cell_prior", "ablation_empty_cell_prior"),
        "density_cond": ("density_cond", "ablation_density_cond"),
        "sparsity_curriculum": ("sparsity_curriculum", "ablation_sparsity_curriculum"),
        "tail_weighted_loss": ("tail_weighted_loss", "ablation_tail_weighted_loss"),
        "tail_alpha": ("tail_alpha", "ablation_tail_alpha"),
        "set_context": ("set_context", "ablation_set_context"),
        "set_context_k": ("set_context_k", "ablation_set_context_k"),
        "adaptive_sigma": ("adaptive_sigma", "ablation_adaptive_sigma"),
        "adaptive_sigma0": ("adaptive_sigma0", "ablation_adaptive_sigma0"),
        "heavy_tailed_prior": ("heavy_tailed_prior", "ablation_heavy_tailed_prior"),
        "heavy_tailed_df": ("heavy_tailed_df", "ablation_heavy_tailed_df"),
        "moe_vfield": ("moe_vfield", "ablation_moe_vfield"),
        "moe_experts": ("moe_experts", "ablation_moe_experts"),
        "moe_load_balance_coef": ("moe_load_balance_coef", "ablation_moe_load_balance_coef"),
        "set_generation": ("set_generation", "ablation_set_generation"),
        "unbalanced_ot": ("unbalanced_ot", "ablation_unbalanced_ot"),
        "unbalanced_ot_reg": ("unbalanced_ot_reg", "ablation_unbalanced_ot_reg"),
        "unbalanced_ot_reg_m": ("unbalanced_ot_reg_m", "ablation_unbalanced_ot_reg_m"),
        "adaptive_unbalanced_ot": ("adaptive_unbalanced_ot", "ablation_adaptive_unbalanced_ot"),
        "adaptive_ot_tail_frac_threshold": ("adaptive_ot_tail_frac_threshold", "ablation_adaptive_ot_tail_frac_threshold"),
        "adaptive_ot_reg_m_low": ("adaptive_ot_reg_m_low", "ablation_adaptive_ot_reg_m_low"),
        "adaptive_ot_reg_m_high": ("adaptive_ot_reg_m_high", "ablation_adaptive_ot_reg_m_high"),
        "contrastive_flow_matching": ("contrastive_flow_matching", "ablation_contrastive_flow_matching"),
        "contrastive_lambda": ("contrastive_lambda", "ablation_contrastive_lambda"),
        "metallicity_aux_target": ("metallicity_aux_target", "ablation_metallicity_aux_target"),
        "preset": ("preset", "ablation_preset"),
    }
    bool_fields = {
        "empty_cell_prior",
        "density_cond",
        "sparsity_curriculum",
        "tail_weighted_loss",
        "set_context",
        "adaptive_sigma",
        "heavy_tailed_prior",
        "moe_vfield",
        "set_generation",
        "unbalanced_ot",
        "adaptive_unbalanced_ot",
        "contrastive_flow_matching",
        "metallicity_aux_target",
    }

    def _as_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        s = str(v).strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Cannot parse boolean ablation flag: {v!r}")

    for field_name, aliases in key_map.items():
        for alias in aliases:
            if alias in mapping and mapping[alias] is not None:
                val = mapping[alias]
                if field_name in bool_fields:
                    val = _as_bool(val)
                data[field_name] = val
                break
    # Bugfix: always keep empty_cell_prior True.
    data["empty_cell_prior"] = True
    return CFMAblationConfig(**data)


def add_ablation_args(parser: argparse.ArgumentParser) -> None:
    """CLI flags for CFM algorithmic ablations / presets."""
    parser.add_argument(
        "--preset",
        "--ablation-preset",
        dest="preset",
        type=str,
        default="baseline",
        choices=["baseline", "paper", "full"],
        help="Ablation preset: baseline (legendary-sweep-26), paper (high-value ON), full (all).",
    )

    def _tri(name: str, dest: str, help_txt: str) -> None:
        g = parser.add_mutually_exclusive_group()
        g.add_argument(f"--{name}", dest=dest, action="store_true", default=None, help=help_txt)
        g.add_argument(f"--no-{name}", dest=dest, action="store_false", help=argparse.SUPPRESS)

    _tri("ablation-density-cond", "density_cond", "Append log10(rate) to Lambda encoder.")
    _tri("ablation-sparsity-curriculum", "sparsity_curriculum", "Cosine anneal uniform→importance sampling.")
    _tri("ablation-tail-weighted-loss", "tail_weighted_loss", "Inverse-density focal CFM loss.")
    parser.add_argument("--ablation-tail-alpha", dest="tail_alpha", type=float, default=None)
    _tri("ablation-set-context", "set_context", "SetTransformer bag context fused with Lambda.")
    parser.add_argument("--ablation-set-context-k", dest="set_context_k", type=int, default=None)
    _tri("ablation-adaptive-sigma", "adaptive_sigma", "Path noise σ ∝ 1/sqrt(rate).")
    parser.add_argument("--ablation-adaptive-sigma0", dest="adaptive_sigma0", type=float, default=None)
    _tri("ablation-heavy-tailed-prior", "heavy_tailed_prior", "Student-t base prior instead of Gaussian.")
    parser.add_argument("--ablation-heavy-tailed-df", dest="heavy_tailed_df", type=float, default=None)
    _tri("ablation-moe-vfield", "moe_vfield", "Soft mixture-of-experts vector field.")
    parser.add_argument("--ablation-moe-experts", dest="moe_experts", type=int, default=None)
    parser.add_argument("--ablation-moe-load-balance-coef", dest="moe_load_balance_coef", type=float, default=None)
    _tri("ablation-set-generation", "set_generation", "Use permutation-equivariant set-catalog CFM.")
    _tri("ablation-unbalanced-ot", "unbalanced_ot", "Unbalanced (vs. exact/balanced) minibatch OT coupling for flow matching.")
    parser.add_argument("--ablation-unbalanced-ot-reg", dest="unbalanced_ot_reg", type=float, default=None)
    parser.add_argument("--ablation-unbalanced-ot-reg-m", dest="unbalanced_ot_reg_m", type=float, default=None)
    _tri("ablation-adaptive-unbalanced-ot", "adaptive_unbalanced_ot",
         "Per-grid-point reg_m: low (more unbalancing) for typical low-tail-fraction grid points, "
         "high (~balanced) for the rare grid points where the tail is already the majority.")
    parser.add_argument("--ablation-adaptive-ot-tail-frac-threshold", dest="adaptive_ot_tail_frac_threshold", type=float, default=None)
    parser.add_argument("--ablation-adaptive-ot-reg-m-low", dest="adaptive_ot_reg_m_low", type=float, default=None)
    parser.add_argument("--ablation-adaptive-ot-reg-m-high", dest="adaptive_ot_reg_m_high", type=float, default=None)
    _tri("ablation-contrastive-flow-matching", "contrastive_flow_matching",
         "Contrastive Flow Matching (Stoica et al. 2025, arXiv:2506.05350): subtract "
         "lambda * ||predicted_v - other_sample's_target_v||^2 so the model can't learn "
         "one averaged velocity that vaguely serves multiple real targets/modes.")
    parser.add_argument("--ablation-contrastive-lambda", dest="contrastive_lambda", type=float, default=None)
    _tri("ablation-metallicity-aux-target", "metallicity_aux_target",
         "Train the flow on (mchirp,q,z,log_metallicity) instead of (mchirp,q,z); the "
         "4th dim is dropped at inference/generation time. Requires a dataset built "
         "with log_metallicity retained (00_sspc_data_generation.py 2026-09-22+).")


def ablation_from_args(args: argparse.Namespace) -> CFMAblationConfig:
    raw = {k: v for k, v in vars(args).items() if v is not None}
    return ablation_from_mapping(raw)


def prefix_quality_metrics(metrics: Dict[str, float], prefix: str) -> Dict[str, float]:
    """Remap catalog_quality_metrics keys under quality/{prefix}_*."""
    out: Dict[str, float] = {}
    for key, value in metrics.items():
        # catalog_quality_metrics uses val/... — rewrite to quality/{prefix}_...
        name = key.split("/", 1)[-1]
        out[f"quality/{prefix}_{name}"] = value
    return out


@dataclass(frozen=True)
class TrainHyperparams:
    # CFM defaults = legendary-sweep-26 (plant-gw-cfm / 9l3bhhrq); diffusion keeps prior HPs via full_defaults().
    lr: float = 5.008661451050681e-5
    hidden_dim: int = 128
    context_dim: int = 64
    batch_size: int = 256
    grad_clip: float = 9.195759152300075
    eta_min: float = 3.7514452244329058e-6
    importance_cap: float = 3.0
    rate_floor_frac: float = 0.01
    n_timesteps: int = 100  # diffusion only
    # 2026-10-08: several Λ cells per gradient step (optimal-transport pairing done
    # within each cell), and an exponential moving average of the weights.
    cells_per_step: int = 1
    ema_decay: float = 0.0

    @classmethod
    def smoke_defaults(cls) -> "TrainHyperparams":
        return replace(cls(), hidden_dim=128, batch_size=64, context_dim=64, lr=2e-4, grad_clip=5.0, eta_min=1e-5)

    @classmethod
    def diffusion_defaults(cls) -> "TrainHyperparams":
        """Pre-winter CFM/diffusion shared HPs (kept for diffusion training)."""
        return cls(
            lr=2e-4,
            hidden_dim=256,
            context_dim=128,
            batch_size=256,
            grad_clip=5.0,
            eta_min=1e-5,
            importance_cap=3.0,
            rate_floor_frac=0.01,
            n_timesteps=100,
        )

    @classmethod
    def full_defaults(cls, emulator: EmulatorKind | None = None) -> "TrainHyperparams":
        if emulator == "diffusion":
            return cls.diffusion_defaults()
        return cls()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_project(kind: WandbKind | EmulatorKind) -> str:
    if kind == "cfm":
        return WANDB_CFM_PROJECT
    if kind == "diffusion":
        return WANDB_DIFFUSION_PROJECT
    if kind == "posterior":
        return WANDB_POSTERIOR_PROJECT
    raise ValueError(f"Unknown wandb project kind: {kind!r}")


def posterior_selection_summary(
    *,
    train_nll_hist: list,
    val_nll_hist: list,
    stopped_early: bool,
    epochs_completed: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summary fields for ranking posterior sweeps (minimize val/nll).

    ``val/nll`` is the **best** (min) over epochs so Bayes/leaderboard match
    early-stopped fine-tune selection; ``val/nll_final`` keeps the last epoch.
    """
    out: Dict[str, Any] = {
        "stopped_early": stopped_early,
        "epochs_completed": epochs_completed,
    }
    if train_nll_hist:
        out["train/nll_final"] = float(train_nll_hist[-1])
    if val_nll_hist:
        best_epoch_1based = int(np.argmin(val_nll_hist)) + 1
        best_nll = float(min(val_nll_hist))
        out["val/nll"] = best_nll
        out["val/nll_final"] = float(val_nll_hist[-1])
        out["val/nll_best"] = best_nll
        out["val/nll_best_epoch"] = best_epoch_1based
        out["selection/nll_best"] = best_nll
        if train_nll_hist and len(train_nll_hist) >= best_epoch_1based:
            out["selection/train_nll_at_best_val"] = float(train_nll_hist[best_epoch_1based - 1])
    if extra:
        out.update(extra)
    return out


def hyperparams_from_mapping(
    mapping: Mapping[str, Any],
    defaults: TrainHyperparams,
    *,
    emulator: EmulatorKind,
) -> TrainHyperparams:
    """Merge CLI / wandb.config values into TrainHyperparams."""
    data = defaults.to_dict()
    key_map = {
        "batch_size": ("batch_size", "batch-size", "n_batch"),
        "hidden_dim": ("hidden_dim", "hidden-dim"),
        "context_dim": ("context_dim", "context-dim"),
        "grad_clip": ("grad_clip", "grad-clip"),
        "eta_min": ("eta_min", "eta-min"),
        "importance_cap": ("importance_cap", "importance-cap"),
        "rate_floor_frac": ("rate_floor_frac", "rate-floor-frac"),
        "n_timesteps": ("n_timesteps", "n-timesteps"),
        "cells_per_step": ("cells_per_step", "cells-per-step"),
        "ema_decay": ("ema_decay", "ema-decay"),
        "lr": ("lr",),
    }
    for field_name, aliases in key_map.items():
        for alias in aliases:
            if alias in mapping and mapping[alias] is not None:
                data[field_name] = mapping[alias]
                break
    if emulator == "cfm":
        data["n_timesteps"] = defaults.n_timesteps
    return TrainHyperparams(**data)


def maybe_init_wandb(
    *,
    emulator: WandbKind | EmulatorKind,
    enabled: bool,
    project: Optional[str],
    run_name: Optional[str],
    config: Dict[str, Any],
    tags: Optional[list[str]] = None,
):
    """Initialize a wandb run when enabled or launched from a sweep agent.

    Sweep agents already bind a run via env vars. Using
    ``reinit="finish_previous"`` there can tear down that run before
    ``define_metric``, which crashed every diffusion trial in n38ady58.
    """
    if not enabled and not os.environ.get("WANDB_SWEEP_ID"):
        return None

    import wandb

    in_sweep = bool(os.environ.get("WANDB_SWEEP_ID"))
    sweep_tags = ["sweep", "screening"] if in_sweep else []
    if tags is not None:
        base_tags = list(tags)
    elif emulator == "posterior":
        base_tags = ["posterior", "inference"]
    else:
        base_tags = [str(emulator), "emulator"]
    init_kwargs: Dict[str, Any] = {
        "project": project or default_project(emulator),
        "name": run_name,
        "config": config,
        "tags": base_tags + sweep_tags,
        "reinit": "finish_previous",
    }
    # Only finish a previous interactive run outside sweep agents.
    if in_sweep:
        init_kwargs.pop("reinit", None)

    run = wandb.init(**init_kwargs)
    if run is None:
        return None
    try:
        configure_wandb_metrics(run)
    except Exception as exc:  # pragma: no cover - defensive; never kill a trial
        print(f"  Warning: wandb define_metric failed ({exc}); continuing without custom axes")
    return run


def log_training_step(
    run,
    *,
    step: int,
    metrics: Dict[str, float],
    step_key: str = "trainer/step",
) -> None:
    """Log scalars. Emulators use trainer/step; posterior uses trainer/epoch."""
    if run is None:
        return
    payload = {step_key: int(step), **metrics}
    run.log(payload, step=int(step))


def finish_wandb_run(
    run,
    *,
    summary: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str] = None,
) -> None:
    if run is None:
        return
    if summary:
        for key, value in summary.items():
            if value is None:
                continue
            run.summary[key] = value
    if checkpoint_path:
        import wandb

        # Per-run artifact names so sweep trials do not collide.
        run_id = getattr(run, "id", None) or "run"
        artifact = wandb.Artifact(
            name=f"{run.project}-checkpoint-{run_id}",
            type="model",
        )
        artifact.add_file(checkpoint_path)
        run.log_artifact(artifact)
    run.finish()


def add_hyperparam_args(parser: argparse.ArgumentParser, *, emulator: EmulatorKind) -> None:
    defaults = TrainHyperparams.full_defaults(emulator)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--hidden-dim", "--hidden_dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--context-dim", "--context_dim", type=int, default=defaults.context_dim)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--grad-clip", "--grad_clip", type=float, default=defaults.grad_clip)
    parser.add_argument("--eta-min", "--eta_min", type=float, default=defaults.eta_min)
    parser.add_argument(
        "--importance-cap", "--importance_cap", type=float, default=defaults.importance_cap
    )
    parser.add_argument(
        "--rate-floor-frac", "--rate_floor_frac", type=float, default=defaults.rate_floor_frac
    )
    parser.add_argument("--cells-per-step", "--cells_per_step", type=int, default=defaults.cells_per_step,
                        help="Λ cells per gradient step; batch = cells_per_step x batch_size events (2026-10-08).")
    parser.add_argument("--ema-decay", "--ema_decay", type=float, default=defaults.ema_decay,
                        help="EMA of weights saved as the checkpoint when > 0 (e.g. 0.999).")
    if emulator == "diffusion":
        parser.add_argument(
            "--n-timesteps", "--n_timesteps", type=int, default=defaults.n_timesteps
        )


def add_wandb_args(parser: argparse.ArgumentParser, *, emulator: WandbKind | EmulatorKind) -> None:
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Log metrics to Weights & Biases (auto-enabled for sweep agents).",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help=f"W&B project (default: {default_project(emulator)}).",
    )
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Optional W&B run name.")


def hyperparams_from_args(args: argparse.Namespace, *, emulator: EmulatorKind) -> TrainHyperparams:
    defaults = (
        TrainHyperparams.smoke_defaults()
        if getattr(args, "smoke_test", False)
        else TrainHyperparams.full_defaults(emulator)
    )
    return hyperparams_from_mapping(vars(args), defaults, emulator=emulator)
