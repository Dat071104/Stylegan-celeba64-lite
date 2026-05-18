# FINAL_CHECKLIST.md

## Environment Checklist

- [ ] Python environment created and activated.
- [ ] `pip install -r requirements.txt` completed.
- [ ] CUDA/GPU availability checked for real training, if applicable.
- [ ] No hardcoded absolute machine-specific paths are required.

## Dataset Checklist

- [ ] CelebA aligned images exist at `data/celeba/img_align_celeba/*.jpg`.
- [ ] `python scripts/prepare_celeba.py` returns PASS.
- [ ] `python dataset.py --data_root data/celeba --max_images 64` runs successfully.
- [ ] `results/data/real_samples_grid.png` exists and shows centered aligned faces.

## Code Checklist

- [ ] `python stylegan_model.py` passes.
- [ ] `python smoke_test.py --data_root data/celeba` passes.
- [ ] Generator output is `(B, 3, 64, 64)` and uses Tanh.
- [ ] Discriminator outputs WGAN scores without sigmoid.
- [ ] StyleGAN generator does not use BatchNorm.
- [ ] Learned constant input is a parameter.

## Training Checklist

- [ ] Smoke training command runs without NaN/Inf losses.
- [ ] `runs/<run_name>/config_snapshot.json` exists.
- [ ] `runs/<run_name>/train_log.json` exists.
- [ ] `runs/<run_name>/z_fixed.pt` exists.
- [ ] Checkpoints exist in `runs/<run_name>/checkpoints/`.
- [ ] Hyperparameter table in the report matches `config_snapshot.json`.

## Generation Checklist

- [ ] `python generate.py --run_dir <stylegan_run> --checkpoint latest --num_w_avg 32` runs.
- [ ] `epoch_progression_fixed_z.png` exists.
- [ ] `random_grid_final.png` exists.
- [ ] `w_interpolation.png` exists.
- [ ] `style_mixing_grid.png` exists.
- [ ] `truncation_comparison.png` exists.
- [ ] Use the same `z_fixed.pt` for progression.

## Evaluation Checklist

- [ ] `python evaluate.py --run_dir <stylegan_run> --data_root data/celeba --fid_num_images <N>` runs.
- [ ] `loss_curves.png` exists.
- [ ] `fid_curve.png` exists.
- [ ] `metrics_summary.csv` exists.
- [ ] FID is computed from individual images, not image grids.
- [ ] Report does not claim final FID from debug FID.
- [ ] Final/report FID uses 5000-10000 images if compute allows.

## Baseline Checklist

- [ ] DCGAN smoke training command runs if baseline is included.
- [ ] `dcgan_random_grid.png` exists if baseline figures are used.
- [ ] `stylegan_vs_dcgan_grid.png` exists if comparison is discussed.
- [ ] `baseline_comparison.csv` is checked before writing baseline claims.
- [ ] Report does not claim DCGAN FID if the CSV says `not_computed`.

## Report Consistency Checklist

- [ ] Report says StyleGAN-v1-lite, not StyleGAN2.
- [ ] Report says simplified educational implementation, not exact paper reproduction.
- [ ] Report states CelebA aligned 64x64.
- [ ] Report states WGAN-GP.
- [ ] Smoke/debug figures are labeled as smoke/debug.
- [ ] Debug FID is labeled as debug and not final.
- [ ] Any final training claims are backed by an actual final run folder.
- [ ] Captions match actual artifact paths in `REPORT_ASSETS.md`.

## Submission Checklist

- [ ] README includes setup, dataset, smoke, train, resume, generate, evaluate, and baseline commands.
- [ ] `REPORT_ASSETS.md` maps report sections to actual files.
- [ ] `FINAL_CHECKLIST.md` is complete.
- [ ] `ARTIFACT_MANIFEST.csv` is up to date.
- [ ] `implementation.md` has an append-only Phase 8 entry.
- [ ] No old logs or failed/debug outputs were deleted to hide status.
- [ ] Known limitations are explicit in README and report.
