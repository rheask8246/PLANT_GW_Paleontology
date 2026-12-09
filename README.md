# PLANT: amortized inference of the cosmic star-formation history from binary black-hole catalogs

PLANT is the code for an MS thesis (UC San Diego, 2026). It uses two neural networks trained on COMPAS simulations of seven binary-physics models.

1. **Emulator.** A conditional flow-matching network generates detected binary black-hole catalogs, in chirp mass, mass ratio and redshift. It can do this for any of the nine metallicity-dependent star-formation-history parameters and any of the physics models.
2. **Posterior network.** A Set Transformer encoder feeds a RealNVP flow. Trained only on emulated catalogs, it infers the nine parameters from a catalog while marginalizing over binary physics.

This repository holds only the code used for the thesis results; data and trained checkpoints are not included. The thesis network is `v5_post_peq`.

## Pipeline

| Step | What | Code |
|---|---|---|
| 1 | COMPAS campaign (seven binary-physics models, baseline + tail-boost sampling) | `slurm/launch_compas_campaign.sh`, `slurm/launch_compas_campaign_more_axes.sh`, `slurm/00e_compas_campaign.sh`, `scripts/defensive_mixture.py` |
| 2 | Convert COMPAS output to per-binary tables with formation efficiencies | `scripts/00d_convert_own_compas.py` |
| 3 | Cosmic integration over Sobol-sampled star-formation histories, detected with O4 p_det | `scripts/00_sspc_data_generation.py`, `scripts/00f_merge_sspc_chunks.py`, `scripts/selection/pdet_o4.py`, `slurm/v4_data.sh`, `slurm/v5_detected_data.sh` |
| 4 | Build the training set, splits and the multi-physics data set | `scripts/02_build_dataset.py`, `scripts/02c_set_splits_by_lam_range.py`, `scratch_tests/splits_from_reference.py`, `scratch_tests/v4_splits_from_v3.py`, `scripts/build_v5_physics.py` |
| 5 | Rate model (expected number of detections) | `scripts/03b_rate_model.py` |
| 6 | Flow-matching emulator | `scripts/04_cfm_emulator.py`, `models/cfm_emulator.py`, `slurm/v5_emulator.sh` |
| 7 | Emulator tests against the simulator noise floor (C2ST, PQMass) and baselines | `scratch_tests/eval_edge.py`, `scratch_tests/eval_distances.py`, `models/simple_baselines.py`, `slurm/eval_baselines_v4.sh` |
| 8 | O4 measurement-error model from GWTC-5.0 posterior samples | `scripts/selection/fetch_gwtc5_cumulative.py`, `scripts/selection/extract_gwtc5_pe_*.py`, `scripts/selection/fit_pe_likelihoods_v3.py`, `scratch_tests/noise_v3_validate_2026-12-05.py` |
| 9 | Posterior network (`v5_post_peq`) | `scripts/05_posterior_network.py`, `models/posterior_network_lite.py`, `slurm/v5_post_peq.sh` |
| 10 | Calibration (coverage, SBC, TARP) on emulator and simulator catalogs, large catalogs | `scratch_tests/eval_v5_posterior.py`, `slurm/rerun_v3_tests.sh`, `slurm/peq_emulator_coverage.sh`, `slurm/v5_main_results.sh`, `slurm/v5_post_largeN.sh` |
| 11 | GWTC-5.0 O4 inference and posterior predictive checks | `scripts/selection/infer_gwtc5.py`, `scratch_tests/ppc_gwtc5_v5.py` |
| 12 | Thesis figures | `scripts/paper_figures/thesis_*.py` (style in `thesis_style.py`) |

`slurm/v5_rebuild_zfix.sh` runs steps 3 to 9 for the multi-physics data set in order. The diffusion and naive Bayes emulators (`scripts/04b_*`, `scripts/04c_*`) appear only in the thesis comparison of generative models.

## Environment

Python 3.11. Install with `pip install -r requirements.txt`. The jobs were run on SDSC Expanse (CPU: `preempt`; GPU: `gpu-shared`, one V100). Paths are set in `plant_paths.py`.
