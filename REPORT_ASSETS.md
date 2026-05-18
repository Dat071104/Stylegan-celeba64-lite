# REPORT_ASSETS.md

## Report Claim Guardrails

What can be claimed:

- The code implements a simplified StyleGAN-v1-lite educational model with mapping network, learned constant input, AdaIN, noise injection, per-layer W support, WGAN-GP training, generation scripts, FID evaluation script, and optional DCGAN baseline script.
- The dataset pipeline uses CelebA aligned images resized to 64x64 with normalization to `[-1, 1]`.
- The current checked-in StyleGAN run `runs/debug_train_smoke` is a smoke/debug run with 5-7 training steps.
- The current checked-in FID values are debug FID values computed with 64 images.
- DCGAN baseline smoke artifacts exist under `runs/dcgan_debug_smoke`.

What cannot be claimed:

- Do not claim this is an exact StyleGAN paper reproduction.
- Do not claim StyleGAN2 or StyleGAN3.
- Do not claim final image quality from smoke/debug checkpoints.
- Do not claim final FID from the 64-image debug FID run.
- Do not claim DCGAN FID because `baseline_comparison.csv` marks it as `not_computed`.
- Do not compare the debug FID directly to the original StyleGAN paper.

## Chapter/Section Mapping

| Report section | Asset | Path | What to discuss | Status |
|---|---|---|---|---|
| Dataset/preprocessing | Real CelebA sample grid | `results/data/real_samples_grid.png` | Show aligned CelebA faces after center crop, resize to 64x64, tensor conversion, normalization/denormalization for display. | FOUND |
| Architecture | Source code | `stylegan_model.py` | Explain StyleGAN-v1-lite modules: mapping network, learned constant input, AdaIN, noise injection, per-layer W, discriminator without sigmoid. | FOUND |
| Architecture | Model summary | `results/debug/model_summary.txt` | Report parameter counts and smoke-test shapes. | FOUND |
| Pre-training smoke | Fake images before training | `results/debug/fake_before_training.png` | Show untrained generator output only as a smoke-test artifact. | FOUND |
| Pre-training smoke | Model smoke summary | `results/debug/model_summary.txt` | Confirm generator/discriminator forward passes and gradient penalty smoke checks. | FOUND |
| Training progression | Fixed-z progression | `runs/debug_train_smoke/figures/epoch_progression_fixed_z.png` | Discuss fixed latent progression across smoke checkpoints, clearly labeled as debug training. | FOUND |
| Random samples | Random final grid | `runs/debug_train_smoke/figures/random_grid_final.png` | Show random samples from the smoke checkpoint, not final-quality images. | FOUND |
| W-space interpolation | Interpolation grid | `runs/debug_train_smoke/figures/w_interpolation.png` | Explain interpolation in W/per-layer style space from the smoke checkpoint. | FOUND |
| Style mixing | Style mixing grid | `runs/debug_train_smoke/figures/style_mixing_grid.png` | Explain per-layer W replacement for style mixing using the smoke checkpoint. | FOUND |
| Truncation | Truncation comparison | `runs/debug_train_smoke/figures/truncation_comparison.png` | Discuss truncation psi comparison from a smoke checkpoint; avoid quality claims. | FOUND |
| Loss curves | Loss curve figure | `runs/debug_train_smoke/metrics/loss_curves.png` | Show smoke-run WGAN-GP loss logging only. | FOUND |
| FID curve | FID curve figure | `runs/debug_train_smoke/metrics/fid_curve.png` | Show debug FID trend using 64 images; not final FID. | FOUND |
| Metrics table | Metrics summary CSV | `runs/debug_train_smoke/metrics/metrics_summary.csv` | Report debug-only FID rows and training metrics. | FOUND |
| DCGAN baseline | DCGAN random grid | `runs/dcgan_debug_smoke/figures/dcgan_random_grid.png` | Show DCGAN smoke samples, not final baseline quality. | FOUND |
| DCGAN baseline | StyleGAN vs DCGAN grid | `runs/dcgan_debug_smoke/figures/stylegan_vs_dcgan_grid.png` | Compare smoke outputs qualitatively only. | FOUND |
| DCGAN baseline | Baseline comparison CSV | `runs/dcgan_debug_smoke/metrics/baseline_comparison.csv` | State StyleGAN debug FID exists, DCGAN FID is not computed. | FOUND |
| Optional noise ablation | Noise ablation figure | `runs/debug_train_smoke/figures/noise_ablation.png` | Optional figure only if noise control is implemented and generated. | MISSING |
| Final long run | Final StyleGAN run | `runs/celeba64_styleganlite_seed42_final/` | Use only if a real longer training run is completed later. | MISSING |

## Suggested Captions

- Real samples: "CelebA aligned training images after the project preprocessing pipeline and denormalization for visualization."
- Fixed-z progression: "Fixed latent samples from the StyleGAN-v1-lite smoke checkpoints. This figure verifies checkpoint loading and fixed-z consistency, not final convergence."
- Random final grid: "Random samples generated from the current smoke checkpoint in `runs/debug_train_smoke`; these should be interpreted as debug outputs."
- W interpolation: "W-space interpolation using the StyleGAN-v1-lite generator from the smoke checkpoint, illustrating that the generation script interpolates latent styles rather than image pixels."
- Style mixing: "Per-layer W style mixing from the smoke checkpoint, demonstrating the implemented style-mixing mechanism."
- Truncation comparison: "Truncation psi comparison from a smoke checkpoint; visual quality is limited by the very short training run."
- Loss curves: "Generator, discriminator, and gradient penalty logs from the smoke training run."
- FID curve: "Debug FID curve computed with 64 real/fake images per checkpoint; this is a pipeline sanity check and not final FID."
- StyleGAN vs DCGAN comparison: "Qualitative smoke-run comparison between StyleGAN-v1-lite and DCGAN. DCGAN FID was not computed in the current baseline CSV."
