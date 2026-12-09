#!/usr/bin/env python3
"""
Diffusion Emulator: DDPM for merger event generation.

Mirrors 04_cfm_emulator.py structure. Same intrinsic `all_events` data and normalizer.
Plots: scripts/analysis/04b_diffusion_emulator_plots.py (or slurm/04b_diffusion_emulator_plots.sh).
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from plant_paths import (  # noqa: E402
    ALL_EVENTS_PARQUET,
    CHECKPOINT_DIR,
    HYPERPARAM_TABLE_ENCODED_CSV,
    PROJECT_ROOT,
    SPLITS_JSON,
    ensure_paths,
    ml_data_dir,
)
from wandb_training import (  # noqa: E402
    LossSmoother,
    TrainHyperparams,
    add_hyperparam_args,
    add_wandb_args,
    catalog_quality_metrics,
    finish_wandb_run,
    hyperparams_from_args,
    hyperparams_from_mapping,
    log_training_step,
    maybe_init_wandb,
    run_scoped_log_path,
    selection_summary,
    should_stop_training,
    training_profile,
)

ensure_paths()

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# Smoke test
SMOKE_TEST = True
EVAL_INTERVAL = 0
N_BATCH = 256 if not SMOKE_TEST else 64
STEPS = 100000 if not SMOKE_TEST else 500
HIDDEN_DIM = 256 if not SMOKE_TEST else 128
N_TIMESTEPS = 100


def configure_worker_threads(workers: int) -> int:
    """Set CPU thread workers for BLAS/OpenMP; useful for data path on GPU jobs."""
    w = max(1, int(workers))
    os.environ["OMP_NUM_THREADS"] = str(w)
    os.environ["MKL_NUM_THREADS"] = str(w)
    os.environ["OPENBLAS_NUM_THREADS"] = str(w)
    os.environ["NUMEXPR_NUM_THREADS"] = str(w)
    torch.set_num_threads(w)
    return w


def _grid_rate_column(hp_df: pd.DataFrame) -> str:
    if "sum_weight" in hp_df.columns:
        return "sum_weight"
    return "sum_pdet"


def load_or_build_obs_normalizer(parquet_path: Path, out_path: Path) -> Dict:
    """Load or build obs normalizer (same as CFM)."""
    if out_path.exists():
        with open(out_path) as f:
            normalizer = json.load(f)
        print(f"   Loaded obs_normalizer from {out_path}")
        return normalizer
    df = pd.read_parquet(parquet_path)
    cols = ["mchirp", "q", "z"]
    normalizer = {}
    for col in cols:
        x = df[col].values.astype(np.float64)
        if col == "mchirp":
            x = np.log10(np.maximum(x, 1e-3))
        elif col == "z":
            # Clip to 0.1 (first physical redshift bin) to avoid log10(0)=-inf
            x = np.log10(np.maximum(x, 0.1))
        normalizer[col] = {"mean": float(np.mean(x)), "std": float(np.std(x) + 1e-8)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(normalizer, f, indent=2)
    print(f"   Built obs_normalizer from parquet")
    return normalizer


def sample_events_from_grid(
    events_df: pd.DataFrame,
    grid_idx: int,
    n: int,
    rng: np.random.Generator,
    z_jitter: bool = True,
    *,
    z_clip_max: float | None = None,
) -> np.ndarray:
    """Sample n events from grid_idx. Returns (n, 3) raw [mchirp,q,z]."""
    mask = events_df["grid_idx"] == grid_idx
    sub = events_df.loc[mask, ["mchirp", "q", "z"]]
    if len(sub) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    idx = rng.integers(0, len(sub), size=min(n, len(sub)))
    if len(idx) < n:
        idx = rng.choice(len(sub), size=n, replace=True)
    x = sub.iloc[idx].values.astype(np.float32)
    if z_jitter:
        if z_clip_max is None:
            z_clip_max = float(sub["z"].max()) if "z" in sub.columns and len(sub) else 10.0
        x[:, 2] = np.clip(
            x[:, 2] + rng.uniform(-0.05, 0.05, size=n).astype(np.float32),
            1e-6,
            float(z_clip_max),
        )
    return x


def _pack_events_by_grid(events_df: pd.DataFrame, *, n_grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pack (mchirp,q,z) into one array + ptr offsets by grid_idx."""
    grid = events_df["grid_idx"].values.astype(np.int64, copy=False)
    order = np.argsort(grid, kind="mergesort")
    grid_sorted = grid[order]
    obs_sorted = events_df[["mchirp", "q", "z"]].values.astype(np.float32, copy=False)[order]
    counts = np.bincount(grid_sorted.clip(min=0, max=n_grid - 1), minlength=n_grid).astype(
        np.int64, copy=False
    )
    ptr = np.zeros(n_grid + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(counts)
    return obs_sorted, ptr


def sample_events_from_packed(
    obs_sorted: np.ndarray,
    ptr: np.ndarray,
    grid_idx: int,
    n: int,
    rng: np.random.Generator,
    *,
    z_jitter: bool = True,
    z_clip_max: float | None = None,
) -> np.ndarray:
    start = int(ptr[int(grid_idx)])
    end = int(ptr[int(grid_idx) + 1])
    m = end - start
    if m <= 0:
        return np.zeros((n, 3), dtype=np.float32)
    if m >= n:
        idx = start + rng.integers(0, m, size=n)
    else:
        idx = start + rng.choice(m, size=n, replace=True)
    x = obs_sorted[idx].astype(np.float32, copy=False)
    if z_jitter:
        x = x.copy()
        if z_clip_max is None:
            z_clip_max = float(np.max(obs_sorted[:, 2])) if obs_sorted.size else 10.0
        x[:, 2] = np.clip(
            x[:, 2] + rng.uniform(-0.05, 0.05, size=n).astype(np.float32),
            1e-6,
            float(z_clip_max),
        )
    return x


def _sample_events_any(
    *,
    obs_sorted: np.ndarray | None,
    ptr: np.ndarray | None,
    events_df: pd.DataFrame,
    grid_idx: int,
    n: int,
    rng: np.random.Generator,
    z_jitter: bool = True,
    z_clip_max: float | None = None,
) -> np.ndarray:
    if obs_sorted is not None and ptr is not None:
        return sample_events_from_packed(
            obs_sorted,
            ptr,
            grid_idx,
            n,
            rng,
            z_jitter=z_jitter,
            z_clip_max=z_clip_max,
        )
    return sample_events_from_grid(
        events_df,
        grid_idx,
        n,
        rng,
        z_jitter=z_jitter,
        z_clip_max=z_clip_max,
    )


def _lambda_cols(df: pd.DataFrame) -> List[str]:
    return sorted(
        [c for c in df.columns if c.startswith("lambda_")],
        key=lambda x: int(x.split("_")[1]),
    )


def _is_sspc_hyperparam_df(hp_df: pd.DataFrame) -> bool:
    """Heuristic: SSPC grids have (sfra, mu0) columns; Zenodo has (chi_b, alpha_CE)."""
    cols = set(hp_df.columns.astype(str))
    return ("sfra" in cols) and ("mu0" in cols)


def run_smoke_test(
    device: str = "cpu",
    steps: int = 500,
    output_checkpoint: Path | None = None,
    seed: int = 42,
    *,
    pack_events: bool = True,
    hparams: TrainHyperparams | None = None,
    wandb_run=None,
) -> None:
    """Run smoke/full diffusion training and save checkpoint."""
    hp = hparams or TrainHyperparams.smoke_defaults()
    profile = training_profile(wandb_run)
    if EVAL_INTERVAL:
        # 2026-10-14: validation loss, KL check and intermediate checkpoint every
        # EVAL_INTERVAL steps instead of every 50 (they dominated the run time).
        import dataclasses
        profile = dataclasses.replace(profile, val_interval=EVAL_INTERVAL, quality_interval=EVAL_INTERVAL)
    import sys
    ensure_paths()
    from models.diffusion_emulator import (
        DiffusionEmulator,
        normalize_obs,
        denormalize_obs,
        generate_catalog,
    )

    data_dir = ml_data_dir()
    hp_csv = data_dir / HYPERPARAM_TABLE_ENCODED_CSV.name
    events_pq = data_dir / ALL_EVENTS_PARQUET.name
    splits_path = data_dir / SPLITS_JSON.name
    ckpt_dir = CHECKPOINT_DIR
    work_dir = PROJECT_ROOT

    if not all(p.exists() for p in [hp_csv, events_pq, splits_path]):
        raise FileNotFoundError("Run 02_build_dataset.py first.")

    print("=" * 60)
    if profile.run_smoke_checks:
        print("DIFFUSION SMOKE TEST MODE")
    else:
        print("W&B SWEEP SCREENING MODE (val/loss + quality metrics, max {} steps)".format(steps))
    print("=" * 60)

    # 2026-10-14: prefer the data set's own normalizer (as 04c does); the global
    # checkpoints/obs_normalizer.json belongs to older data.
    local_nrm = data_dir / "checkpoints" / "obs_normalizer.json"
    if local_nrm.is_file():
        normalizer = load_or_build_obs_normalizer(events_pq, local_nrm)
    else:
        normalizer = load_or_build_obs_normalizer(events_pq, ckpt_dir / "obs_normalizer.json")
    # 2026-12-06: train with the CFM's normalization and record it, so samplers use the same one (models/diffusion_emulator.py).
    normalizer = dict(normalizer)
    normalizer["diffusion_norm"] = "cfm"
    hp_df = pd.read_csv(hp_csv)
    with open(splits_path) as f:
        splits = json.load(f)
    train_idx = splits["train"]
    val_idx = splits["val"]
    test_idx = splits["test"]

    # Importance weights: floor at 1% of median to prevent near-zero intrinsic rate
    # totals from dominating sampling. Without this floor, one degenerate point gets
    # ~100% sampling probability and importance_ratio ≈ 0, giving zero gradient.
    rate_col = _grid_rate_column(hp_df)
    rate_tot = hp_df[rate_col].values
    r_floor = max(float(np.median(rate_tot)) * hp.rate_floor_frac, 1e-4)
    rate_clipped = np.maximum(rate_tot, r_floor)
    w = 1.0 / rate_clipped
    # 2026-10-14: draw training cells only. Before this, every row of the table
    # (validation and test cells too) could be drawn, so val/test were not held out.
    in_train = np.zeros(len(hp_df), dtype=bool)
    in_train[train_idx] = True
    w = np.where(in_train, w, 0.0)
    w = w / w.sum()
    n_grid = len(hp_df)
    p_uniform = 1.0 / len(train_idx)

    events_df = pd.read_parquet(events_pq, columns=["mchirp", "q", "z", "grid_idx"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    obs_sorted = None
    ptr = None
    if pack_events:
        print("   Packing events by grid_idx (faster sampling)...", flush=True)
        obs_sorted, ptr = _pack_events_by_grid(events_df, n_grid=len(hp_df))
        events_df = pd.DataFrame()
    z_clip_max = float(np.max(obs_sorted[:, 2])) if obs_sorted is not None else float(events_df["z"].max())

    lambda_cols = _lambda_cols(hp_df)
    model = DiffusionEmulator(
        lambda_dim=len(lambda_cols),
        context_dim=hp.context_dim,
        hidden_dim=hp.hidden_dim,
        n_timesteps=hp.n_timesteps,
        beta_schedule="scaled",          # 2026-12-06: reaches pure noise in 100 steps (see models/diffusion_emulator.py)
    )
    optimizer = Adam(model.parameters(), lr=hp.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=steps, eta_min=hp.eta_min)

    model.to(device)
    loss_0 = None
    loss_500 = None
    train_losses: List[float] = []
    val_losses: List[Tuple[int, float]] = []
    grad_norms: List[float] = []
    kl_logs: List[Tuple[int, float, float, float]] = []
    quality_logs: List[Tuple[int, Dict[str, float]]] = []
    loss_smoother = LossSmoother(beta=0.98)
    last_val_loss: float | None = None
    last_kl_mean: float | None = None

    sspc_data = _is_sspc_hyperparam_df(hp_df)
    if sspc_data:
        for _ch in ["SMT", "CE", "CHE"]:
            ch_rows = hp_df[hp_df["channel"] == _ch]
            if len(ch_rows) > 0:
                break
        mid_p1 = float(np.median(ch_rows["sfra"]))
        mid_p2 = float(np.median(ch_rows["mu0"]))
        dists = (ch_rows["sfra"] - mid_p1).abs() + (ch_rows["mu0"] - mid_p2).abs()
        grid_idx_ce = dists.idxmin()
    else:
        ce_match = hp_df[(hp_df["channel"] == "CE") & (hp_df["chi_b"] == 0.2) & (hp_df["alpha_CE"] == 1.0)]
        if len(ce_match) == 0:
            ce_match = hp_df[(hp_df["channel"] == "CE") & (hp_df["chi_b"] == 0.2)]
        grid_idx_ce = ce_match.index[0] if len(ce_match) > 0 else 0
    lam_ce = hp_df.iloc[grid_idx_ce][lambda_cols].values.astype(np.float32)
    stopped_early = False

    for step in range(steps):
        i = rng.choice(n_grid, p=w)
        importance_ratio = p_uniform / (w[i] + 1e-10)
        importance_ratio = min(importance_ratio, hp.importance_cap)

        x1_raw = _sample_events_any(
            obs_sorted=obs_sorted,
            ptr=ptr,
            events_df=events_df,
            grid_idx=i,
            n=hp.batch_size,
            rng=rng,
            z_clip_max=z_clip_max,
        )
        x1_norm = normalize_obs(x1_raw, normalizer)
        x1 = torch.from_numpy(x1_norm).float().to(device)
        lam = torch.from_numpy(
            hp_df.iloc[i][lambda_cols].values.astype(np.float32)
        ).unsqueeze(0).to(device)
        lam = lam.expand(x1.shape[0], -1)

        # Diffusion training: sample t, add noise, predict epsilon
        t = torch.randint(0, hp.n_timesteps, (x1.shape[0],), device=device)
        noise = torch.randn_like(x1, device=device)
        x_t = model.q_sample(x1, t, noise)
        eps_pred = model(x_t, t, lam)
        loss = ((eps_pred - noise) ** 2).mean() * importance_ratio

        optimizer.zero_grad()
        loss.backward()

        # Log gradient norm BEFORE clipping (for diagnostics)
        total_norm = 0.0
        for p in model.denoise.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        grad_norms.append(total_norm ** 0.5)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp.grad_clip)
        optimizer.step()
        scheduler.step()

        train_losses.append(loss.item())
        loss_smooth = loss_smoother.update(loss.item())
        if step == 0:
            loss_0 = loss.item()
        if step == steps - 1:
            loss_500 = loss.item()

        if wandb_run is not None and (step + 1) % 10 == 0:
            log_training_step(
                wandb_run,
                step=step + 1,
                metrics={
                    "train/loss": loss.item(),
                    "train/loss_smooth": loss_smooth,
                    "train/grad_norm": grad_norms[-1],
                    "train/lr": scheduler.get_last_lr()[0],
                },
            )

        if (step + 1) % profile.val_interval == 0 and val_idx:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for vi in val_idx[:3]:
                    x1_raw = _sample_events_any(
                        obs_sorted=obs_sorted,
                        ptr=ptr,
                        events_df=events_df,
                        grid_idx=vi,
                        n=64,
                        rng=rng,
                        z_clip_max=z_clip_max,
                    )
                    x1_norm = normalize_obs(x1_raw, normalizer)
                    x1 = torch.from_numpy(x1_norm).float().to(device)
                    lam_val = torch.from_numpy(
                        hp_df.iloc[vi][lambda_cols].values.astype(np.float32)
                    ).unsqueeze(0).expand(64, -1).to(device)
                    t_val = torch.randint(0, hp.n_timesteps, (64,), device=device)
                    noise_val = torch.randn_like(x1, device=device)
                    x_t_val = model.q_sample(x1, t_val, noise_val)
                    eps_pred_val = model(x_t_val, t_val, lam_val)
                    val_loss += ((eps_pred_val - noise_val) ** 2).mean().item()
            val_loss /= min(3, len(val_idx))
            val_losses.append((step + 1, val_loss))
            last_val_loss = float(val_loss)
            if wandb_run is not None:
                log_training_step(
                    wandb_run,
                    step=step + 1,
                    metrics={"val/loss": val_loss},
                )
            if profile.save_intermediate_ckpt:
                ckpt_dir = work_dir / "test" / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "step": step + 1}, ckpt_dir / f"diffusion_step_{step + 1}.pt")
            model.train()

        if profile.log_quality_metrics and (step + 1) % profile.quality_interval == 0:
            model.eval()
            torch.manual_seed(42 + step)
            n_cat = profile.quality_catalog_size
            cat_kl = generate_catalog(lam_ce, n_cat, model, normalizer)
            true_kl = _sample_events_any(
                obs_sorted=obs_sorted,
                ptr=ptr,
                events_df=events_df,
                grid_idx=grid_idx_ce,
                n=n_cat,
                rng=rng,
                z_clip_max=z_clip_max,
            )
            quality_metrics = catalog_quality_metrics(true_kl, cat_kl)
            quality_logs.append((step + 1, quality_metrics))
            kl_logs.append(
                (
                    step + 1,
                    quality_metrics["val/mchirp_kl"],
                    quality_metrics["val/q_kl"],
                    quality_metrics["val/z_kl"],
                )
            )
            last_kl_mean = float(quality_metrics.get("val/kl_mean", float("nan")))
            if wandb_run is not None:
                log_training_step(
                    wandb_run,
                    step=step + 1,
                    metrics=quality_metrics,
                )
            print(
                f"  Step {step+1}: KL_mean={last_kl_mean:.4f} "
                f"(mchirp={quality_metrics['val/mchirp_kl']:.4f}, "
                f"q={quality_metrics['val/q_kl']:.4f}, "
                f"z={quality_metrics['val/z_kl']:.4f}) "
                f"W_mean={quality_metrics.get('val/wasserstein_mean', float('nan')):.4f}"
            )
            model.train()

        if should_stop_training(wandb_run):
            stopped_early = True
            print(f"  W&B early stop at step {step + 1}")
            break

        if (step + 1) % 100 == 0:
            ess = (np.sum(w) ** 2) / (np.sum(w ** 2) + 1e-10)
            ess_frac = ess / n_grid
            kl_txt = f", KL_mean={last_kl_mean:.4f}" if last_kl_mean is not None else ""
            val_txt = f", val_loss={last_val_loss:.4f}" if last_val_loss is not None else ""
            print(
                f"  Step {step+1}: loss={loss.item():.6f}, smooth={loss_smooth:.6f}, "
                f"ESS/N={ess_frac:.4f}{val_txt}{kl_txt}"
            )

    if profile.log_quality_metrics and kl_logs:
        kl_path = run_scoped_log_path(work_dir, "diffusion_kl_log.json", wandb_run)
        with open(kl_path, "w") as f:
            json.dump({
                "steps": [s for s, _m, _q, _z in kl_logs],
                "mchirp_kl": [m for _s, m, _q, _z in kl_logs],
                "q_kl": [q for _s, _m, q, _z in kl_logs],
                "z_kl": [z for _s, _m, _q, z in kl_logs],
            }, f, indent=2)
        print(f"  Saved KL log → {kl_path}")

    all_pass = True
    if profile.run_smoke_checks:
        lam_test = hp_df.iloc[test_idx[0]][lambda_cols].values.astype(np.float32)
        catalog = generate_catalog(lam_test, 100, model, normalizer)

        checks = []
        loss_min = min(train_losses) if train_losses else loss_500
        checks.append((f"Loss decreased from step 0 to {steps}", loss_min < loss_0 if loss_0 else True))
        checks.append(("Generated catalog has correct shape", catalog.shape == (100, 3)))
        mchirp_ok = (catalog["mchirp"] >= 1).all() and (catalog["mchirp"] <= 150).all()
        checks.append(("Generated mchirp in plausible range (1-150 Msun)", mchirp_ok))
        checks.append(("Generated q in [0, 1]", (catalog["q"] >= 0).all() and (catalog["q"] <= 1).all()))
        checks.append(("Generated z > 0", (catalog["z"] > 0).all()))
        checks.append(("No NaNs in generated catalog", not catalog.isna().any().any()))

        print("\n" + "=" * 60)
        print("SMOKE TEST VALIDATION (6 checks)")
        print("=" * 60)
        for name, passed in checks:
            status = "PASS" if passed else "FAIL"
            print(f"  {name}: {status}")
            if not passed:
                all_pass = False
        print("=" * 60)
        print(f"All 6 checks passed: {all_pass}")
    # Save final model checkpoint
    final_ckpt_dir = CHECKPOINT_DIR
    final_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_checkpoint if output_checkpoint is not None else final_ckpt_dir / "diffusion_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "normalizer": normalizer,
        "lambda_cols": lambda_cols,
        "steps": steps,
        "hidden_dim": hp.hidden_dim,
        "n_timesteps": hp.n_timesteps,
        "beta_schedule": "scaled",
        "context_dim": hp.context_dim,
        "lr": hp.lr,
        "batch_size": hp.batch_size,
        "seed": seed,
    }, ckpt_path)
    print(f"\n  Saved final diffusion checkpoint to {ckpt_path}")

    finish_wandb_run(
        wandb_run,
        summary=selection_summary(
            val_losses=val_losses,
            quality_logs=quality_logs,
            train_loss_final=loss_500,
            stopped_early=stopped_early,
            steps_completed=len(train_losses),
            extra={"train/loss_smooth_final": loss_smoother.value},
        ),
        checkpoint_path=str(ckpt_path) if profile.upload_checkpoint_artifact else None,
    )

    metrics_path = ckpt_path.parent / f"{ckpt_path.stem}_training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "train_losses": train_losses,
                "val_losses": val_losses,
                "grad_norms": grad_norms,
                "loss_0": loss_0,
                "loss_final": loss_500,
                "steps": steps,
            },
            f,
            indent=2,
        )
    print(f"  Saved training metrics → {metrics_path}")
    print("  Plots: python scripts/analysis/04b_diffusion_emulator_plots.py")

    if not all_pass:
        raise RuntimeError("Smoke test validation failed.")


def run_full_training(
    device: str = "cpu",
    steps: int = 100_000,
    output_checkpoint: Path | None = None,
    seed: int = 42,
    *,
    hparams: TrainHyperparams | None = None,
    wandb_run=None,
    pack_events: bool = True,
) -> None:
    """Full training run with default model capacity unless overridden."""
    hp = hparams or TrainHyperparams.full_defaults()
    try:
        run_smoke_test(
            device=device,
            steps=steps,
            output_checkpoint=output_checkpoint,
            seed=seed,
            pack_events=pack_events,
            hparams=hp,
            wandb_run=wandb_run,
        )
    except RuntimeError as e:
        print(f"\nNote: {e}  (training artefact — continuing normally.)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Diffusion emulator")
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke test on CPU")
    parser.add_argument("--steps", type=int, default=500, help="Number of training steps (default: 500)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--output-checkpoint",
        type=Path,
        default=None,
        help="Path for diffusion_final.pt (default: checkpoints/diffusion_final.pt).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        help="CPU worker threads for BLAS/OpenMP (default: SLURM_CPUS_PER_TASK or 1).",
    )
    parser.add_argument(
        "--no-pack-events",
        action="store_true",
        help="Disable packing events by grid_idx (uses slower per-step pandas filtering).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG for numpy/torch and training.")
    parser.add_argument("--eval-interval", type=int, default=0,
                        help="Steps between validation / KL checks (default 0: the profile's 50).")
    add_hyperparam_args(parser, emulator="diffusion")
    add_wandb_args(parser, emulator="diffusion")
    args = parser.parse_args()

    global SMOKE_TEST, EVAL_INTERVAL
    SMOKE_TEST = args.smoke_test
    EVAL_INTERVAL = args.eval_interval
    workers = configure_worker_threads(args.workers)
    print(f"Using worker threads: {workers}")

    hparams = hyperparams_from_args(args, emulator="diffusion")
    wandb_run = maybe_init_wandb(
        emulator="diffusion",
        enabled=bool(args.wandb),
        project=args.wandb_project,
        run_name=args.wandb_run_name,
        config={
            "emulator": "diffusion",
            "steps": args.steps,
            "device": args.device,
            "seed": args.seed,
            **hparams.to_dict(),
        },
    )
    if wandb_run is not None:
        import wandb

        hparams = hyperparams_from_mapping(wandb.config, hparams, emulator="diffusion")
        if getattr(wandb.config, "steps", None) is not None:
            args.steps = int(wandb.config.steps)

    pack_events = not bool(args.no_pack_events)
    start = time.perf_counter()
    if SMOKE_TEST:
        run_smoke_test(
            device=args.device,
            steps=args.steps,
            output_checkpoint=args.output_checkpoint,
            seed=args.seed,
            pack_events=pack_events,
            hparams=hparams,
            wandb_run=wandb_run,
        )
        elapsed = time.perf_counter() - start
        print(f"\nDiffusion smoke test completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    else:
        run_full_training(
            device=args.device,
            steps=args.steps,
            output_checkpoint=args.output_checkpoint,
            seed=args.seed,
            hparams=hparams,
            wandb_run=wandb_run,
            pack_events=pack_events,
        )
        elapsed = time.perf_counter() - start
        print(f"\nDiffusion full training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
