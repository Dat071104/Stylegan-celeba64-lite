import argparse
import os
import time
from datetime import datetime

import torch
import torch.optim as optim

import config
from dataset import create_dataloader
from stylegan_model import Generator, Discriminator
from utils import (
    set_seed, ensure_dir, gradient_penalty, save_image_grid,
    save_json, load_json, save_checkpoint, load_checkpoint
)

def get_run_name(args):
    if args.run_name:
        return args.run_name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"celeba64_styleganlite_seed{config.SEED}_{timestamp}"

def main():
    parser = argparse.ArgumentParser(description="StyleGAN-v1-lite Training")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--sample_every", type=int, default=None)
    parser.add_argument("--ckpt_every", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)

    # 1. Setup config overrides
    data_root = args.data_root if args.data_root is not None else config.DATA_ROOT
    total_steps = args.total_steps if args.total_steps is not None else config.TOTAL_STEPS
    batch_size = args.batch_size if args.batch_size is not None else config.BATCH_SIZE
    sample_every = args.sample_every if args.sample_every is not None else config.SAMPLE_EVERY
    ckpt_every = args.ckpt_every if args.ckpt_every is not None else config.CKPT_EVERY
    num_workers = args.num_workers if args.num_workers is not None else config.NUM_WORKERS

    set_seed(config.SEED)

    # 2. Setup run folder
    if args.resume:
        run_dir = os.path.dirname(os.path.dirname(args.resume))
    else:
        run_name = get_run_name(args)
        run_dir = os.path.join(config.RUNS_DIR, run_name)
    
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    sample_dir = os.path.join(run_dir, "samples")
    ensure_dir(ckpt_dir)
    ensure_dir(sample_dir)

    # 3. Models
    G = Generator(
        z_dim=config.Z_DIM,
        w_dim=config.W_DIM,
        mapping_layers=config.MAPPING_LAYERS,
        channels=config.CHANNELS
    ).to(device)

    D = Discriminator(
        channels=config.CHANNELS
    ).to(device)

    # 4. Optimizers
    opt_G = optim.Adam(G.parameters(), lr=config.LR_G, betas=config.BETAS)
    opt_D = optim.Adam(D.parameters(), lr=config.LR_D, betas=config.BETAS)

    # 5. State variables
    step = 0
    images_seen = 0
    epoch_equiv = 0.0

    train_log = {
        "config": {
            "data_root": data_root,
            "total_steps": total_steps,
            "batch_size": batch_size,
            "z_dim": config.Z_DIM,
            "w_dim": config.W_DIM,
            "lr_g": config.LR_G,
            "lr_d": config.LR_D,
            "betas": config.BETAS,
            "gp_lambda": config.GP_LAMBDA,
            "n_critic": config.N_CRITIC,
            "seed": config.SEED
        },
        "steps": [],
        "g_loss": [],
        "d_loss": [],
        "d_real": [],
        "d_fake": [],
        "gp": [],
        "time_sec": [],
        "images_seen": [],
        "epoch_equiv": [],
        "samples": {},
        "checkpoints": {},
        "fid": {}
    }

    # 6. Fixed Latent
    z_fixed_path = os.path.join(run_dir, "z_fixed.pt")
    if args.resume:
        print(f"Resuming from {args.resume}")
        checkpoint = load_checkpoint(args.resume, device=device)
        G.load_state_dict(checkpoint['G'])
        D.load_state_dict(checkpoint['D'])
        opt_G.load_state_dict(checkpoint['opt_G'])
        opt_D.load_state_dict(checkpoint['opt_D'])
        step = checkpoint['step']
        images_seen = checkpoint['images_seen']
        epoch_equiv = checkpoint['epoch_equiv']
        train_log = checkpoint['train_log']
        z_fixed = torch.load(checkpoint['z_fixed_path'], map_location=device)
    else:
        save_json(train_log["config"], os.path.join(run_dir, "config_snapshot.json"))
        z_fixed = torch.randn(64, config.Z_DIM, device=device)
        torch.save(z_fixed, z_fixed_path)

    log_path = os.path.join(run_dir, "train_log.json")

    # 7. Dataloader
    loader = create_dataloader(
        data_root=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True
    )
    dataset_size = len(loader.dataset)

    # 8. Training loop
    print("Starting training...")
    G.train()
    D.train()
    
    data_iter = iter(loader)
    start_time = time.time()

    while step < total_steps:
        # Train Discriminator
        for _ in range(config.N_CRITIC):
            try:
                real_imgs = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                real_imgs = next(data_iter)
            
            real_imgs = real_imgs.to(device)
            current_batch_size = real_imgs.size(0)
            
            # Forward real
            d_real = D(real_imgs)
            
            # Forward fake
            z = torch.randn(current_batch_size, config.Z_DIM, device=device)
            with torch.no_grad():
                fake_imgs = G(z)
            d_fake = D(fake_imgs.detach())
            
            # Gradient penalty
            gp = gradient_penalty(D, real_imgs, fake_imgs.detach(), device=device)
            
            # Loss
            loss_D = d_fake.mean() - d_real.mean() + config.GP_LAMBDA * gp
            
            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

        # Train Generator
        z = torch.randn(batch_size, config.Z_DIM, device=device)
        fake_imgs = G(z)
        d_fake_G = D(fake_imgs)
        loss_G = -d_fake_G.mean()
        
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
        
        # Update state
        step += 1
        images_seen += batch_size * (config.N_CRITIC + 1)
        epoch_equiv = images_seen / dataset_size
        
        # Logging
        train_log["steps"].append(step)
        train_log["g_loss"].append(loss_G.item())
        train_log["d_loss"].append(loss_D.item())
        train_log["d_real"].append(d_real.mean().item())
        train_log["d_fake"].append(d_fake.mean().item())
        train_log["gp"].append(gp.item())
        train_log["time_sec"].append(time.time() - start_time)
        train_log["images_seen"].append(images_seen)
        train_log["epoch_equiv"].append(epoch_equiv)
        
        if step % 10 == 0 or step == total_steps:
            save_json(train_log, log_path)
            print(f"Step {step}/{total_steps} | D: {loss_D.item():.4f} | G: {loss_G.item():.4f} | GP: {gp.item():.4f}")

        # Samples
        if step % sample_every == 0 or step == total_steps:
            G.eval()
            with torch.no_grad():
                sample_imgs = []
                for i in range(0, z_fixed.size(0), batch_size):
                    sample_imgs.append(G(z_fixed[i:i+batch_size]).cpu())
                sample_imgs = torch.cat(sample_imgs, dim=0)
            sample_path = os.path.join(sample_dir, f"step_{step:06d}_fixed.png")
            save_image_grid(sample_imgs, sample_path, nrow=8)
            train_log["samples"][step] = sample_path
            G.train()

        # Checkpoints
        if step % ckpt_every == 0 or step == total_steps:
            ckpt_path = os.path.join(ckpt_dir, f"step_{step:06d}.pt")
            latest_path = os.path.join(ckpt_dir, f"latest.pt")
            
            save_checkpoint(ckpt_path, step, epoch_equiv, images_seen, G, D, opt_G, opt_D, train_log["config"], train_log, z_fixed_path)
            save_checkpoint(latest_path, step, epoch_equiv, images_seen, G, D, opt_G, opt_D, train_log["config"], train_log, z_fixed_path)
            train_log["checkpoints"][step] = ckpt_path
            save_json(train_log, log_path)
            print(f"Saved checkpoint: {ckpt_path}")

    print("Training complete!")

if __name__ == "__main__":
    main()
