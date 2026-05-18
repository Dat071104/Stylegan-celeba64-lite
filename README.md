# StyleGAN-v1-lite CelebA 64x64

Educational implementation of **StyleGAN-v1-lite** trained from scratch on **CelebA aligned faces** at **64x64** using **PyTorch**, **WGAN-GP**, and **FID evaluation**.

## Scope Disclaimer

- This project implements a simplified **StyleGAN-v1-lite** model from scratch.
- Dataset target: CelebA aligned images at 64x64.
- Framework: PyTorch.
- Training objective: WGAN-GP.
- Evaluation metric: FID through the project evaluation script.
- This is **not** an exact reproduction of the original StyleGAN paper.
- This is **not** StyleGAN2 or StyleGAN3.
- Current checked-in run artifacts are smoke/debug outputs unless a separate longer final run is added.

## Repository Structure

```text
.
|-- config.py
|-- dataset.py
|-- stylegan_model.py
|-- train.py
|-- generate.py
|-- evaluate.py
|-- dcgan_baseline.py
|-- smoke_test.py
|-- utils.py
|-- scripts/
|   `-- prepare_celeba.py
|-- results/
|   |-- data/
|   `-- debug/
|-- runs/
|   |-- debug_train_smoke/
|   `-- dcgan_debug_smoke/
|-- REPORT_ASSETS.md
|-- FINAL_CHECKLIST.md
`-- ARTIFACT_MANIFEST.csv
```

## Environment Setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

GPU is recommended for real training. The smoke commands are intentionally small and can be used to verify the pipeline.

## Dataset Setup

Expected layout:

```text
data/celeba/img_align_celeba/*.jpg
```

The project uses CelebA aligned and cropped images. If downloading from Kaggle manually or with the Kaggle CLI, place/extract the dataset under `data/celeba/`, then run:

```bash
python scripts/prepare_celeba.py
```

If the download creates a nested folder such as `data/celeba/img_align_celeba/img_align_celeba/*.jpg`, the helper can fix common layouts:

```bash
python scripts/prepare_celeba.py --fix
```

## Phase Commands

Dataset smoke test:

```bash
python dataset.py --data_root data/celeba --max_images 64
```

Architecture smoke test:

```bash
python stylegan_model.py
```

Full smoke test:

```bash
python smoke_test.py --data_root data/celeba
```

StyleGAN smoke training:

```bash
python train.py --data_root data/celeba --run_name debug_train_smoke --total_steps 5 --batch_size 4 --sample_every 2 --ckpt_every 5 --num_workers 0
```

Resume example:

```bash
python train.py --resume runs/debug_train_smoke/checkpoints/latest.pt --data_root data/celeba --run_name debug_train_smoke --total_steps 7 --batch_size 4 --sample_every 2 --ckpt_every 2 --num_workers 0
```

Generation:

```bash
python generate.py --run_dir runs/debug_train_smoke --checkpoint latest --num_w_avg 32
```

Evaluation with debug FID:

```bash
python evaluate.py --run_dir runs/debug_train_smoke --data_root data/celeba --fid_num_images 64 --batch_size 8 --num_workers 0 --max_checkpoints 2
```

DCGAN baseline smoke training:

```bash
python dcgan_baseline.py train --data_root data/celeba --run_name dcgan_debug_smoke --total_steps 5 --batch_size 8 --sample_every 2 --ckpt_every 5 --num_workers 0
```

DCGAN baseline generation:

```bash
python dcgan_baseline.py generate --run_dir runs/dcgan_debug_smoke --checkpoint latest
```

StyleGAN vs DCGAN smoke comparison:

```bash
python dcgan_baseline.py compare --stylegan_run_dir runs/debug_train_smoke --dcgan_run_dir runs/dcgan_debug_smoke
```

## Suggested Final Training

The command below is a suggested non-smoke run. It has not been run unless a matching run folder exists and contains its own `config_snapshot.json`, checkpoints, figures, and metrics.

```bash
python train.py --data_root data/celeba --run_name celeba64_styleganlite_seed42_final --total_steps 40000 --batch_size 32 --sample_every 1000 --ckpt_every 5000 --num_workers 2
```

## Suggested Final Evaluation

For report-level FID, use the final run directory and a larger image count. If compute allows, use 5000-10000 images.

```bash
python evaluate.py --run_dir runs/celeba64_styleganlite_seed42_final --data_root data/celeba --fid_num_images 10000 --batch_size 32 --num_workers 2
```

Do not report debug FID from 64 images as final FID.

## Output Folders

- `results/data/`: dataset sanity outputs such as real image grids.
- `results/debug/`: model smoke-test outputs before training.
- `runs/<run_name>/samples/`: fixed latent samples saved during training.
- `runs/<run_name>/checkpoints/`: model checkpoints and `latest.pt`.
- `runs/<run_name>/figures/`: generated report/demo figures.
- `runs/<run_name>/metrics/`: loss plots, FID plots, summary CSVs, and individual FID images.

## Current Available Artifacts

These paths were found during the Phase 8 scan:

- `results/data/real_samples_grid.png`
- `results/debug/fake_before_training.png`
- `results/debug/model_summary.txt`
- `runs/debug_train_smoke/figures/epoch_progression_fixed_z.png`
- `runs/debug_train_smoke/figures/random_grid_final.png`
- `runs/debug_train_smoke/figures/w_interpolation.png`
- `runs/debug_train_smoke/figures/style_mixing_grid.png`
- `runs/debug_train_smoke/figures/truncation_comparison.png`
- `runs/debug_train_smoke/metrics/loss_curves.png`
- `runs/debug_train_smoke/metrics/fid_curve.png`
- `runs/debug_train_smoke/metrics/metrics_summary.csv`
- `runs/dcgan_debug_smoke/figures/dcgan_random_grid.png`
- `runs/dcgan_debug_smoke/figures/stylegan_vs_dcgan_grid.png`
- `runs/dcgan_debug_smoke/metrics/baseline_comparison.csv`

Current StyleGAN metrics are from `runs/debug_train_smoke` using 5-7 training steps and debug FID with 64 images. Current DCGAN baseline artifacts are from `runs/dcgan_debug_smoke` using 5 training steps. `baseline_comparison.csv` marks DCGAN FID as `not_computed`.

## Limitations

- Resolution is fixed at 64x64.
- The model is a simplified StyleGAN-v1-lite educational implementation.
- Smoke/debug outputs may not show final image quality.
- Debug FID with small sample count is not final and should not be compared to paper results.
- DCGAN FID should not be claimed if `baseline_comparison.csv` says `not_computed`.
- Compute/time limits may prevent long training runs.
- Results are not directly comparable to the original StyleGAN paper because the architecture, resolution, training budget, and evaluation setup differ.
