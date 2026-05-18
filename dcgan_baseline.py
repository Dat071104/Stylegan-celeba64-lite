import argparse
import os
import json
import math
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image, make_grid
from PIL import Image
import matplotlib.pyplot as plt

import config
from dataset import create_dataloader
from utils import set_seed, ensure_dir, denormalize_to_01, load_checkpoint

class DCGANGenerator(nn.Module):
    def __init__(self, z_dim=100, ngf=64):
        super().__init__()
        self.main = nn.Sequential(
            # input is Z, going into a convolution
            nn.ConvTranspose2d(z_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # state size. (ngf*8) x 4 x 4
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # state size. (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # state size. (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # state size. (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. (3) x 64 x 64
        )

    def forward(self, input):
        return self.main(input.view(input.size(0), -1, 1, 1))

class DCGANDiscriminator(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        self.main = nn.Sequential(
            # input is (3) x 64 x 64
            nn.Conv2d(3, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf) x 32 x 32
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*2) x 16 x 16
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*4) x 8 x 8
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            # No sigmoid for BCEWithLogitsLoss
        )

    def forward(self, input):
        return self.main(input).view(-1, 1)

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(config.RUNS_DIR, args.run_name)
    ensure_dir(run_dir)
    ensure_dir(os.path.join(run_dir, "checkpoints"))
    ensure_dir(os.path.join(run_dir, "samples"))
    
    set_seed(config.SEED)
    
    # Save config
    config_snapshot = {
        "run_name": args.run_name,
        "total_steps": args.total_steps,
        "batch_size": args.batch_size,
        "z_dim": 100,
        "model": "DCGAN"
    }
    with open(os.path.join(run_dir, "config_snapshot.json"), "w") as f:
        json.dump(config_snapshot, f, indent=2)
        
    G = DCGANGenerator(z_dim=100).to(device)
    D = DCGANDiscriminator().to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    
    optimizerD = optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerG = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    dataloader = create_dataloader(
        data_root=args.data_root, 
        batch_size=args.batch_size, 
        num_workers=args.num_workers,
        drop_last=True
    )
    
    z_fixed = torch.randn(64, 100, device=device)
    torch.save(z_fixed, os.path.join(run_dir, "z_fixed.pt"))
    
    train_log = {"steps": [], "g_loss": [], "d_loss": []}
    
    step = 0
    data_iter = iter(dataloader)
    
    while step < args.total_steps:
        try:
            real_data = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            real_data = next(data_iter)
            
        real_data = real_data.to(device)
        b_size = real_data.size(0)
        
        # Train D
        D.zero_grad()
        label_real = torch.ones(b_size, 1, device=device)
        output_real = D(real_data)
        errD_real = criterion(output_real, label_real)
        
        z = torch.randn(b_size, 100, device=device)
        fake_data = G(z)
        label_fake = torch.zeros(b_size, 1, device=device)
        output_fake = D(fake_data.detach())
        errD_fake = criterion(output_fake, label_fake)
        
        errD = errD_real + errD_fake
        if torch.isnan(errD) or torch.isinf(errD):
            print("NaN/Inf in D loss. Stopping.")
            break
            
        errD.backward()
        optimizerD.step()
        
        # Train G
        G.zero_grad()
        label_real_G = torch.ones(b_size, 1, device=device)
        output_fake_G = D(fake_data)
        errG = criterion(output_fake_G, label_real_G)
        
        if torch.isnan(errG) or torch.isinf(errG):
            print("NaN/Inf in G loss. Stopping.")
            break
            
        errG.backward()
        optimizerG.step()
        
        step += 1
        
        if step % args.sample_every == 0 or step == args.total_steps:
            with torch.no_grad():
                G.eval()
                fake = G(z_fixed)
                G.train()
                fake_01 = denormalize_to_01(fake)
                save_image(fake_01, os.path.join(run_dir, "samples", f"step_{step:06d}.png"), nrow=8)
                
            train_log["steps"].append(step)
            train_log["g_loss"].append(errG.item())
            train_log["d_loss"].append(errD.item())
            with open(os.path.join(run_dir, "train_log.json"), "w") as f:
                json.dump(train_log, f, indent=2)
                
        if step % args.ckpt_every == 0 or step == args.total_steps:
            ckpt = {
                "step": step,
                "G": G.state_dict(),
                "D": D.state_dict(),
                "opt_G": optimizerG.state_dict(),
                "opt_D": optimizerD.state_dict(),
                "config": config_snapshot
            }
            torch.save(ckpt, os.path.join(run_dir, "checkpoints", f"step_{step:06d}.pt"))
            torch.save(ckpt, os.path.join(run_dir, "checkpoints", "latest.pt"))

def generate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.run_dir
    ckpt_path = os.path.join(run_dir, "checkpoints", args.checkpoint)
    if args.checkpoint == "latest":
        ckpt_path = os.path.join(run_dir, "checkpoints", "latest.pt")
        
    ckpt = torch.load(ckpt_path, map_location=device)
    G = DCGANGenerator(z_dim=100).to(device)
    G.load_state_dict(ckpt["G"])
    G.eval()
    
    set_seed(42)
    with torch.no_grad():
        z = torch.randn(64, 100, device=device)
        fake = G(z)
        fake_01 = denormalize_to_01(fake)
        figures_dir = os.path.join(run_dir, "figures")
        ensure_dir(figures_dir)
        save_image(fake_01, os.path.join(figures_dir, "dcgan_random_grid.png"), nrow=8)
        print(f"Saved dcgan_random_grid.png to {figures_dir}")

def compare(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ensure_dir(os.path.join(args.dcgan_run_dir, "figures"))
    ensure_dir(os.path.join(args.dcgan_run_dir, "metrics"))
    
    set_seed(42)
    
    # 1. DCGAN fake
    dcgan_ckpt_path = os.path.join(args.dcgan_run_dir, "checkpoints", "latest.pt")
    if not os.path.exists(dcgan_ckpt_path):
        print("DCGAN latest checkpoint not found. Exiting.")
        return
        
    ckpt_dcgan = torch.load(dcgan_ckpt_path, map_location=device)
    G_dcgan = DCGANGenerator(z_dim=100).to(device)
    G_dcgan.load_state_dict(ckpt_dcgan["G"])
    G_dcgan.eval()
    dcgan_step = ckpt_dcgan["step"]
    
    with torch.no_grad():
        z_dcgan = torch.randn(16, 100, device=device)
        fake_dcgan = G_dcgan(z_dcgan)
        fake_dcgan_01 = denormalize_to_01(fake_dcgan)
        
    # 2. StyleGAN fake
    stylegan_found = False
    fake_stylegan_01 = None
    stylegan_step = 0
    if os.path.exists(args.stylegan_run_dir):
        stylegan_ckpt_path = os.path.join(args.stylegan_run_dir, "checkpoints", "latest.pt")
        if os.path.exists(stylegan_ckpt_path):
            from stylegan_model import Generator as StyleGANGenerator
            ckpt_stylegan = load_checkpoint(stylegan_ckpt_path, device)
            G_stylegan = StyleGANGenerator().to(device)
            G_stylegan.load_state_dict(ckpt_stylegan["G"])
            G_stylegan.eval()
            stylegan_step = ckpt_stylegan.get("step", 0)
            with torch.no_grad():
                z_stylegan = torch.randn(16, config.Z_DIM, device=device)
                fake_stylegan = G_stylegan(z_stylegan)
                fake_stylegan_01 = denormalize_to_01(fake_stylegan)
            stylegan_found = True
            
    if stylegan_found:
        grid_dcgan = make_grid(fake_dcgan_01, nrow=8)
        grid_stylegan = make_grid(fake_stylegan_01, nrow=8)
        
        # Concat along height
        combined = torch.cat([grid_stylegan, grid_dcgan], dim=1)
        save_image(combined, os.path.join(args.dcgan_run_dir, "figures", "stylegan_vs_dcgan_grid.png"))
        print(f"Saved stylegan_vs_dcgan_grid.png to {os.path.join(args.dcgan_run_dir, 'figures')}")
    else:
        print("StyleGAN run not found or valid checkpoint not found. Skipped comparison figure.")
        
    # 3. Baseline metrics CSV
    # Read StyleGAN metrics if available
    stylegan_fid = ""
    stylegan_fid_num = ""
    stylegan_debug = ""
    if stylegan_found:
        stylegan_metrics_path = os.path.join(args.stylegan_run_dir, "metrics", "metrics_summary.csv")
        if os.path.exists(stylegan_metrics_path):
            with open(stylegan_metrics_path, "r") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if len(rows) > 0:
                    last_row = rows[-1]
                    stylegan_fid = last_row.get("fid", "")
                    stylegan_fid_num = last_row.get("fid_num_images", "")
                    stylegan_debug = last_row.get("debug", "")

    csv_path = os.path.join(args.dcgan_run_dir, "metrics", "baseline_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "run_dir", "checkpoint_step", "training_budget_steps", "fid", "fid_num_images", "debug", "notes"])
        if stylegan_found:
            writer.writerow(["StyleGAN-v1-lite", args.stylegan_run_dir, stylegan_step, stylegan_step, stylegan_fid, stylegan_fid_num, stylegan_debug, "From phase 6 evaluation"])
        writer.writerow(["DCGAN", args.dcgan_run_dir, dcgan_step, dcgan_step, "", "", "", "not_computed"])
        
    print(f"Saved baseline metrics to {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    
    # Train parser
    train_p = subparsers.add_parser("train")
    train_p.add_argument("--data_root", type=str, default=config.DATA_ROOT)
    train_p.add_argument("--run_name", type=str, required=True)
    train_p.add_argument("--total_steps", type=int, default=5)
    train_p.add_argument("--batch_size", type=int, default=8)
    train_p.add_argument("--sample_every", type=int, default=2)
    train_p.add_argument("--ckpt_every", type=int, default=5)
    train_p.add_argument("--num_workers", type=int, default=0)
    
    # Generate parser
    gen_p = subparsers.add_parser("generate")
    gen_p.add_argument("--run_dir", type=str, required=True)
    gen_p.add_argument("--checkpoint", type=str, default="latest")
    
    # Compare parser
    comp_p = subparsers.add_parser("compare")
    comp_p.add_argument("--stylegan_run_dir", type=str, required=True)
    comp_p.add_argument("--dcgan_run_dir", type=str, required=True)
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train(args)
    elif args.mode == "generate":
        generate(args)
    elif args.mode == "compare":
        compare(args)
