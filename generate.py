import argparse
import os
import glob
import torch
import torchvision.utils as vutils
from pathlib import Path

import config
from stylegan_model import Generator
from utils import set_seed, ensure_dir, save_image_grid, load_checkpoint

def load_generator(checkpoint_path, device):
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    cfg = checkpoint.get('config', {})
    z_dim = cfg.get('z_dim', config.Z_DIM)
    w_dim = cfg.get('w_dim', config.W_DIM)
    
    G = Generator(
        z_dim=z_dim,
        w_dim=w_dim,
        mapping_layers=config.MAPPING_LAYERS,
        channels=config.CHANNELS
    ).to(device)
    
    G.load_state_dict(checkpoint['G'])
    G.eval()
    
    return G, checkpoint

def generate_progression(run_dir, output_dir, device, max_checkpoints=None):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    z_fixed_path = os.path.join(run_dir, "z_fixed.pt")
    
    if not os.path.exists(z_fixed_path):
        print(f"Skipping progression: z_fixed.pt not found in {run_dir}")
        return None
        
    z_fixed = torch.load(z_fixed_path, map_location=device)
    z_fixed = z_fixed[:64] # Ensure we only use up to 64 images
    
    checkpoints = sorted(glob.glob(os.path.join(ckpt_dir, "step_*.pt")))
    if not checkpoints:
        print(f"Skipping progression: No step_*.pt checkpoints found in {ckpt_dir}")
        return None
        
    if max_checkpoints and len(checkpoints) > max_checkpoints:
        # Sample evenly
        indices = torch.linspace(0, len(checkpoints) - 1, max_checkpoints).long().tolist()
        checkpoints = [checkpoints[i] for i in indices]
        
    print(f"Generating progression from {len(checkpoints)} checkpoints...")
    
    all_images = []
    
    # We will pick a subset of z_fixed to fit horizontally (e.g. 8 columns)
    # Then each row corresponds to a checkpoint.
    # To keep the image grid reasonable, let's take 8 images per checkpoint.
    z_subset = z_fixed[:8]
    
    for ckpt_path in checkpoints:
        G, _ = load_generator(ckpt_path, device)
        with torch.no_grad():
            imgs = G(z_subset).cpu()
        all_images.append(imgs)
        
    all_images = torch.cat(all_images, dim=0) # Shape: (num_checkpoints * 8, 3, 64, 64)
    
    out_path = os.path.join(output_dir, "epoch_progression_fixed_z.png")
    save_image_grid(all_images, out_path, nrow=8)
    print(f"Saved {out_path}")
    return out_path

def generate_random_grid(G, device, output_dir, num_random=64, seed=42):
    set_seed(seed)
    z = torch.randn(num_random, G.z_dim, device=device)
    with torch.no_grad():
        imgs = []
        batch_size = 16
        for i in range(0, num_random, batch_size):
            imgs.append(G(z[i:i+batch_size]).cpu())
        imgs = torch.cat(imgs, dim=0)
        
    out_path = os.path.join(output_dir, "random_grid_final.png")
    save_image_grid(imgs, out_path, nrow=8)
    print(f"Saved {out_path}")
    return out_path

def generate_w_interpolation(G, device, output_dir, steps=8):
    set_seed(42)
    # Generate 8 pairs of interpolation
    # Each row will be an interpolation from z1 to z2
    num_pairs = 8
    z1 = torch.randn(num_pairs, G.z_dim, device=device)
    z2 = torch.randn(num_pairs, G.z_dim, device=device)
    
    all_images = []
    with torch.no_grad():
        ws1 = G.get_ws(z1) # (8, num_layers, w_dim)
        ws2 = G.get_ws(z2)
        
        alphas = torch.linspace(0, 1, steps, device=device)
        for i in range(num_pairs):
            pair_images = []
            for alpha in alphas:
                ws_interp = ws1[i] * (1 - alpha) + ws2[i] * alpha
                ws_interp = ws_interp.unsqueeze(0) # (1, num_layers, w_dim)
                img = G(ws=ws_interp).cpu()
                pair_images.append(img)
            all_images.append(torch.cat(pair_images, dim=0))
            
    all_images = torch.cat(all_images, dim=0) # (num_pairs * steps, 3, 64, 64)
    out_path = os.path.join(output_dir, "w_interpolation.png")
    save_image_grid(all_images, out_path, nrow=steps)
    print(f"Saved {out_path}")
    return out_path

def generate_style_mixing(G, device, output_dir):
    set_seed(42)
    # We want a style mixing grid. 
    # Let's say 4 sources A and 4 sources B.
    # The grid will be 5x5: Top-left empty, Top row: Sources B, Left col: Sources A.
    # Inner 4x4: mixed images.
    
    num_A = 4
    num_B = 4
    z_A = torch.randn(num_A, G.z_dim, device=device)
    z_B = torch.randn(num_B, G.z_dim, device=device)
    
    with torch.no_grad():
        ws_A = G.get_ws(z_A)
        ws_B = G.get_ws(z_B)
        
        imgs_A = G(ws=ws_A).cpu()
        imgs_B = G(ws=ws_B).cpu()
        
        num_layers = G.num_style_layers
        
        # Mix coarse layers (e.g. 0 to 3)
        mix_points = [0, 1, 2, 3] 
        
        # We will create a grid
        # 1 blank + num_B
        blank = torch.ones(1, 3, 64, 64)
        
        rows = []
        # First row: blank, then B images
        rows.append(torch.cat([blank, imgs_B], dim=0))
        
        for i in range(num_A):
            row_imgs = [imgs_A[i:i+1]]
            for j in range(num_B):
                ws_mix = ws_A[i:i+1].clone()
                # Copy coarse styles from B
                for layer in mix_points:
                    ws_mix[:, layer] = ws_B[j:j+1, layer]
                
                mix_img = G(ws=ws_mix).cpu()
                row_imgs.append(mix_img)
            rows.append(torch.cat(row_imgs, dim=0))
            
    all_images = torch.cat(rows, dim=0)
    out_path = os.path.join(output_dir, "style_mixing_grid.png")
    save_image_grid(all_images, out_path, nrow=num_B + 1)
    print(f"Saved {out_path}")
    return out_path

def estimate_w_avg(G, device, num_w_avg=1000):
    z = torch.randn(num_w_avg, G.z_dim, device=device)
    with torch.no_grad():
        # process in batches to avoid memory issues
        batch_size = 128
        w_sum = None
        for i in range(0, num_w_avg, batch_size):
            z_batch = z[i:i+batch_size]
            w_batch = G.mapping(z_batch)
            if w_sum is None:
                w_sum = w_batch.sum(dim=0)
            else:
                w_sum += w_batch.sum(dim=0)
        w_avg = w_sum / num_w_avg
    return w_avg

def generate_truncation(G, device, output_dir, w_avg, psis=[0.5, 0.7, 1.0]):
    set_seed(42)
    num_samples = 8
    z = torch.randn(num_samples, G.z_dim, device=device)
    
    with torch.no_grad():
        w = G.mapping(z) # (num_samples, w_dim)
        
        all_images = []
        for psi in psis:
            w_trunc = w_avg.unsqueeze(0) + psi * (w - w_avg.unsqueeze(0))
            ws_trunc = w_trunc.unsqueeze(1).expand(-1, G.num_style_layers, -1)
            imgs = G(ws=ws_trunc).cpu()
            all_images.append(imgs)
            
    all_images = torch.cat(all_images, dim=0)
    out_path = os.path.join(output_dir, "truncation_comparison.png")
    # Each row is a different psi value
    save_image_grid(all_images, out_path, nrow=num_samples)
    print(f"Saved {out_path} (rows correspond to psi: {psis})")
    return out_path

def generate_noise_ablation(G, device, output_dir):
    # This requires explicit noise control which might not be implemented cleanly.
    # StyleGAN-v1-lite NoiseInjection creates noise internally if None.
    # If we want to ablate, we'd need to pass explicit zero noise or fixed noise.
    # Since G() does not accept noise arguments easily, we will skip it.
    print("Skipping noise ablation: Explicit noise passing not fully supported in G forward.")
    return "skipped"

def main():
    parser = argparse.ArgumentParser(description="StyleGAN-v1-lite Generation")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to run directory")
    parser.add_argument("--checkpoint", type=str, default="latest", help="Checkpoint filename or path")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for figures")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_random", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--truncation_psis", type=float, nargs="+", default=[0.5, 0.7, 1.0])
    parser.add_argument("--num_w_avg", type=int, default=1000)
    parser.add_argument("--max_checkpoints", type=int, default=8, help="Max checkpoints for progression grid")
    
    args = parser.parse_args()
    device = torch.device(args.device)
    
    # Resolve checkpoint path
    if args.checkpoint == "latest":
        ckpt_path = os.path.join(args.run_dir, "checkpoints", "latest.pt")
    elif os.path.exists(args.checkpoint):
        ckpt_path = args.checkpoint
    else:
        ckpt_path = os.path.join(args.run_dir, "checkpoints", args.checkpoint)
        
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        
    # Resolve output dir
    if args.output_dir is None:
        args.output_dir = os.path.join(args.run_dir, "figures")
    ensure_dir(args.output_dir)
    
    print(f"Loading checkpoint {ckpt_path}...")
    G, _ = load_generator(ckpt_path, device)
    
    print("Generating progression...")
    generate_progression(args.run_dir, args.output_dir, device, max_checkpoints=args.max_checkpoints)
    
    print("Generating random grid...")
    generate_random_grid(G, device, args.output_dir, num_random=args.num_random, seed=args.seed)
    
    print("Generating W-space interpolation...")
    generate_w_interpolation(G, device, args.output_dir)
    
    print("Generating style mixing...")
    generate_style_mixing(G, device, args.output_dir)
    
    print(f"Estimating W_avg using {args.num_w_avg} samples...")
    w_avg = estimate_w_avg(G, device, num_w_avg=args.num_w_avg)
    print("Generating truncation comparison...")
    generate_truncation(G, device, args.output_dir, w_avg, psis=args.truncation_psis)
    
    generate_noise_ablation(G, device, args.output_dir)
    
    print(f"All outputs saved to {args.output_dir}")

if __name__ == "__main__":
    main()
