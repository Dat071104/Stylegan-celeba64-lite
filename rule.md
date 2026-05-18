# rule.md

## 0. Purpose

This file defines the mandatory workflow for all coding and audit agents working on this project.

Every agent MUST read this file and `implementation.md` before writing, editing, debugging, or auditing code.

Project target:

- Topic: StyleGAN
- Implementation: StyleGAN-v1-lite from scratch
- Dataset: CelebA aligned faces
- Resolution: 64x64
- Framework: PyTorch
- Main loss: WGAN-GP
- Main metric: FID
- Main demo evidence:
  - fixed latent progression across checkpoints
  - training loss curves
  - FID curve
  - generated image grids
  - style mixing
  - W-space interpolation
  - optional DCGAN baseline

This is a simplified educational implementation, NOT an exact reproduction of the original StyleGAN paper.

---

## 1. Non-negotiable startup rule

Before doing any work, every agent MUST:

1. Read `rule.md`.
2. Read `implementation.md`.
3. Identify:
   - current phase
   - last completed phase
   - known bugs
   - unresolved blockers
   - files already created/modified
   - audit status of the previous phase
4. Continue from the latest valid implementation state.
5. Avoid repeating old failed fixes unless there is a new reason.

The agent must begin its response with:

```text
READ_STATUS:
- rule.md read: yes
- implementation.md read: yes
- current phase detected: <phase name/number>
- previous audit status: <PASS / FAIL / NOT_RUN / UNKNOWN>
- planned action: <short summary>

If the agent cannot read either file, it must stop and report the issue.

2. Global project scope lock

The implementation must stay within this scope unless explicitly changed by the human owner.

Locked scope
Item	Decision
Model	StyleGAN-v1-lite
Dataset	CelebA aligned
Image size	64x64
Framework	PyTorch
Loss	WGAN-GP
Metric	FID
Main architecture	Mapping Network, AdaIN, Noise Injection, learned constant input, per-layer style injection
Output activation	Tanh
Image range	[-1, 1] during training
Saved image range	[0, 1] after denormalization
Final claim	simplified StyleGAN-style implementation, not full StyleGAN reproduction
Do NOT change without explicit approval
Dataset
Resolution
Model family
Loss type
FID preprocessing
Checkpoint format
Run folder convention
Report claims
3. Required repository structure

Target structure:

stylegan_celeba64/
  rule.md
  implementation.md
  config.py
  dataset.py
  stylegan_model.py
  train.py
  generate.py
  evaluate.py
  dcgan_baseline.py
  utils.py
  requirements.txt
  README.md

  results/
    debug/
    samples/
    checkpoints/
    metrics/
    figures/
    fid_real/
    fid_fake/

  runs/
    celeba64_styleganlite_seed42/
      config_snapshot.json
      train_log.json
      z_fixed.pt
      checkpoints/
      samples/
      metrics/
      figures/

Allowed changes:

The run folder may include timestamp suffix.
dcgan_baseline.py is optional until the bonus phase.
Additional helper files are allowed if they do not create circular dependencies.
4. Dependency rule

No circular dependencies.

Recommended dependency direction:

config.py
  ↓
utils.py
  ↓
dataset.py        stylegan_model.py
  ↓               ↓
train.py
  ↓
generate.py
  ↓
evaluate.py
  ↓
report figures

Rules:

generate.py must NOT import from train.py.
Shared checkpoint loading/saving utilities belong in utils.py.
Shared image saving/denormalization utilities belong in utils.py.
All hyperparameters must come from config.py or config snapshot.
Avoid hardcoded absolute paths such as /content/drive/....
5. Phase workflow

The project must progress through phases.

Each phase has:

Implementation prompt
Implementation result
Execution/check output
Audit prompt
Audit verdict
Fix prompt if needed
Final audit before moving to next phase

Allowed loop:

Implementation attempt 1
→ Audit 1
→ Fix attempt 1
→ Audit 2
→ Fix attempt 2 if needed
→ Audit 3
→ PASS or BLOCKED

Maximum recommended loop per phase: 2–3 fix cycles.

If still failing after 3 audit cycles, stop and mark the phase as BLOCKED in implementation.md.

6. Mandatory prompt header for every agent

Every implementation or audit prompt must start with this header:

PROJECT:
StyleGAN-v1-lite from scratch on CelebA aligned 64x64 using PyTorch, WGAN-GP, and FID evaluation.

MANDATORY FILES TO READ FIRST:
1. rule.md
2. implementation.md

CURRENT PHASE:
<phase number and name>

ROLE:
<Implementation Agent / Audit Agent / Fix Agent>

CURRENT OBJECTIVE:
<one clear objective>

DO NOT:
- Do not skip reading rule.md and implementation.md.
- Do not change locked scope.
- Do not silently change hyperparameters.
- Do not move to the next phase unless audit says PASS.
- Do not claim a feature exists unless it is implemented and tested.
- Do not delete previous implementation logs.
7. Required implementation response format

Every implementation agent must end with:

IMPLEMENTATION_REPORT:
- phase: <phase>
- files created:
  - <file>
- files modified:
  - <file>
- key decisions:
  - <decision>
- tests/checks run:
  - <command or manual check>
- results:
  - <pass/fail/partial>
- known issues:
  - <issue or none>
- ready_for_audit: <yes/no>
- suggested_audit_focus:
  - <specific thing audit should check>

The agent must also update implementation.md with an append-only entry.

8. Required audit response format

Every audit agent must produce:

AUDIT_REPORT:
- phase: <phase>
- verdict: <PASS / FAIL / PARTIAL / BLOCKED>
- summary:
  - <short summary>
- checked items:
  - <item>: <pass/fail>
- critical issues:
  - <issue or none>
- non-critical issues:
  - <issue or none>
- required fixes before next phase:
  - <fix or none>
- allowed_to_continue_to_next_phase: <yes/no>
- next_phase_readiness:
  - <what is ready>
  - <what is missing>

Audit agents must be strict.

If a phase lacks required tests, output files, or consistency checks, the verdict must not be PASS.

9. Required fix response format

Every fix agent must end with:

FIX_REPORT:
- phase: <phase>
- audit issues addressed:
  - <issue>
- files modified:
  - <file>
- fix summary:
  - <summary>
- tests/checks run:
  - <command or check>
- results:
  - <pass/fail/partial>
- remaining issues:
  - <issue or none>
- ready_for_reaudit: <yes/no>

The fix agent must update implementation.md.

10. Phase definitions and acceptance gates
Phase 0 — Scope lock and repo setup

Required files:

config.py
requirements.txt
README.md
rule.md
implementation.md
base folders

Required checks:

Project structure exists.
README states this is StyleGAN-v1-lite, not exact StyleGAN reproduction.
Config contains all main hyperparameters.
No training code required yet.

PASS condition:

Repository structure is ready.
Scope is documented.
Config is the single source of truth.
Phase 1 — Dataset pipeline

Required files:

dataset.py
dataset utilities in utils.py if needed

Required behavior:

Load CelebA aligned images.
Center crop 178.
Resize to 64x64.
Convert to tensor.
Normalize to [-1, 1].
Use drop_last=True.

Required transform:

transforms.Compose([
    transforms.CenterCrop(178),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

Required output:

results/data/real_samples_grid.png

Required tests:

Batch shape is (B, 3, 64, 64).
Batch min is >= -1.0 or close due to numeric tolerance.
Batch max is <= 1.0 or close due to numeric tolerance.
Denormalized image grid looks like centered faces.

PASS condition:

Dataset pipeline is correct.
Real sample grid is saved.
FID real preprocessing will be consistent with training preprocessing.
Phase 2 — Architecture skeleton

Required files:

stylegan_model.py
supporting utilities if needed

Required components:

PixelNorm
MappingNetwork
AdaIN
NoiseInjection
ConstantInput
StyleConvBlock
SynthesisNetwork
Generator
Discriminator
MinibatchStdDev

Required model behavior:

Generator input: (B, Z_DIM)
Generator output: (B, 3, 64, 64)
Generator output range: Tanh, approximately [-1, 1]
Discriminator input: (B, 3, 64, 64)
Discriminator output: scalar score per image
No sigmoid in discriminator when using WGAN-GP.
No BatchNorm in StyleGAN generator.
Learned constant input must be nn.Parameter, not random tensor created each forward.
Per-layer W support should exist for style mixing.

PASS condition:

All required components exist.
Forward pass works.
Shapes are correct.
Architecture matches StyleGAN-v1-lite spirit.
Phase 3 — Unit smoke tests

Required output:

results/debug/model_summary.txt
results/debug/fake_before_training.png

Required tests:

G = Generator().to(device)
D = Discriminator().to(device)

z = torch.randn(4, Z_DIM).to(device)
fake = G(z)

assert fake.shape == (4, 3, 64, 64)
assert fake.min() >= -1.05 and fake.max() <= 1.05

score = D(fake)
assert score.shape in [(4, 1), (4,)]

real = next(iter(loader)).to(device)
gp = gradient_penalty(D, real, fake.detach())
assert torch.isfinite(gp)

PASS condition:

G forward works.
D forward works.
Gradient penalty works.
Fake image before training is saved.
No NaN/Inf in smoke test.
Phase 4 — Training loop

Required files:

train.py
checkpoint utilities in utils.py

Required loss:

D_loss = D(fake).mean() - D(real).mean() + GP_LAMBDA * GP
G_loss = -D(fake).mean()

Required training behavior:

Uses WGAN-GP.
Uses fixed latent vector saved once as z_fixed.pt.
Saves fixed-z samples every SAMPLE_EVERY.
Saves checkpoint every CKPT_EVERY.
Logs losses and metrics to train_log.json.
Saves config_snapshot.json.
Supports resume from checkpoint.
Tracks step, images_seen, and epoch_equiv.

Required checkpoint format:

{
  "step": step,
  "epoch_equiv": epoch_equiv,
  "G": G.state_dict(),
  "D": D.state_dict(),
  "opt_G": opt_G.state_dict(),
  "opt_D": opt_D.state_dict(),
  "config": config_dict,
  "train_log": log_dict,
  "z_fixed_path": ".../z_fixed.pt"
}

PASS condition:

Short smoke training runs without crash.
No NaN loss.
Checkpoint can be saved and loaded.
Fixed-z sample is generated.
Log file is valid JSON.
Phase 5 — Generation scripts

Required file:

generate.py

Required outputs:

epoch_progression_fixed_z.png
random_grid_final.png
w_interpolation.png
style_mixing_grid.png
truncation_comparison.png
noise_ablation.png

noise_ablation.png is optional if noise control is implemented.

Required behavior:

Uses checkpoint files.
Uses the same z_fixed.pt for epoch progression.
Does not use random latent vectors for progression.
Generates W-space interpolation by interpolating W, not image pixels.
Generates style mixing using per-layer W.

PASS condition:

Required figures are generated.
Same latent vectors are used across checkpoint progression.
Style mixing is real per-layer mixing, not whole-z swapping.
Phase 6 — Evaluation

Required file:

evaluate.py

Required outputs:

fid_curve.png
loss_curves.png
metrics_summary.csv
fid_real/
fid_fake_step_<step>/

Required behavior:

Save individual images for FID, not image grids.
Use same preprocessing for real FID images as training real images.
Compute FID at multiple checkpoints if available.
Generate loss curves from train_log.json.
Prefer 10,000 real and fake images for final FID.
Debug FID can use fewer images but must be labeled as debug only.

PASS condition:

FID pipeline is reproducible.
FID curve exists.
Loss curves exist.
Metrics summary table exists.
Evaluation does not compare unfairly to original StyleGAN paper.
Phase 7 — Optional DCGAN baseline

Required file:

dcgan_baseline.py

Required outputs:

dcgan_random_grid.png
stylegan_vs_dcgan_grid.png
baseline_comparison.csv

Required behavior:

Same dataset.
Same resolution.
Same preprocessing.
Similar training budget if possible.
Same FID pipeline.

PASS condition:

DCGAN baseline runs.
Comparison is fair and clearly labeled as bonus.
Phase 8 — README and report integration

Required README sections:

Project description
Scope disclaimer
Installation
Dataset setup
Training command
Resume command
Generation command
Evaluation command
Output folder explanation
Known limitations

Required report alignment:

Hyperparameter table must match config_snapshot.json.
Report must not claim unimplemented features.
Report must include:
real sample grid
architecture explanation
fixed latent progression
random final grid
loss curves
FID curve
style mixing if implemented
W interpolation if implemented
limitations

PASS condition:

A fresh reader can install, train, generate, and evaluate from README.
Report claims match code outputs.
11. Global consistency rules
Config consistency

All major hyperparameters must come from config.py or config snapshot.

Do not hardcode values like:

z = torch.randn(64, 512)

Use:

z = torch.randn(batch_size, Z_DIM, device=device)
Data consistency

The same preprocessing must be used for:

training images
real sample grid
FID real images
Latent consistency

The same z_fixed.pt must be used for:

samples during training
epoch progression
report figures
Checkpoint consistency

Every checkpoint must contain:

model states
optimizer states
config
training log or path to training log
step
epoch equivalent
fixed latent path
Report-code consistency

The report must match actual code and logs.

Do not write:

StyleGAN2 if code is StyleGAN-v1-lite
full reproduction if code is simplified
FID from paper if dataset/resolution/compute differ
style mixing if style mixing script does not work
12. Forbidden mistakes

Do NOT:

Submit only a notebook.
Use a pretrained StyleGAN and claim it was trained from scratch.
Use CIFAR/MNIST after locking CelebA.
Train 128x128 or 256x256 before 64x64 works.
Use random latent vectors for progression figures.
Compute FID from image grids.
Add sigmoid to WGAN-GP discriminator.
Use BatchNorm in StyleGAN generator.
Use random constant input each forward.
Claim MinibatchStdDev exists if not implemented.
Leave README without commands.
Leave checkpoints without config/log.
Silently change hyperparameters mid-run.
Delete old debug notes from implementation.md.