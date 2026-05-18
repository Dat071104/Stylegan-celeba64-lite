from pathlib import Path

# Project scope lock
PROJECT_NAME = "stylegan_celeba64"

# Reproducibility
SEED = 42

# Dataset
DATA_ROOT = "img_align_celeba"
IMAGE_SIZE = 64
BATCH_SIZE = 64
NUM_WORKERS = 4

# Training/runtime placeholders (used in later phases)
Z_DIM = 512
W_DIM = 512
MAPPING_LAYERS = 8
CHANNELS = {
    4: 512,
    8: 512,
    16: 256,
    32: 128,
    64: 64,
}

# Training constants
LR_G = 1e-4
LR_D = 1e-4
BETAS = (0.0, 0.99)
GP_LAMBDA = 10.0
N_CRITIC = 1
TOTAL_STEPS = 40000
SAMPLE_EVERY = 1000
CKPT_EVERY = 5000
FID_EVERY = 10000

# Output directories
RESULTS_DIR = "results"
RUNS_DIR = "runs"

# Standard subfolders
RESULTS_DATA_DIR = str(Path(RESULTS_DIR) / "data")
RESULTS_DEBUG_DIR = str(Path(RESULTS_DIR) / "debug")
RESULTS_SAMPLES_DIR = str(Path(RESULTS_DIR) / "samples")
RESULTS_CHECKPOINTS_DIR = str(Path(RESULTS_DIR) / "checkpoints")
RESULTS_METRICS_DIR = str(Path(RESULTS_DIR) / "metrics")
RESULTS_FIGURES_DIR = str(Path(RESULTS_DIR) / "figures")
RESULTS_FID_REAL_DIR = str(Path(RESULTS_DIR) / "fid_real")
RESULTS_FID_FAKE_DIR = str(Path(RESULTS_DIR) / "fid_fake")
