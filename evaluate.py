import argparse
import os
import json
import csv
import math
import torch
import torchvision.transforms as transforms
from torchvision.utils import save_image
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

import config
from dataset import create_dataloader, denormalize_to_01
from stylegan_model import Generator
from utils import load_checkpoint, set_seed

# Try importing torchmetrics FID
try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    FID_AVAILABLE = True
except ImportError:
    FID_AVAILABLE = False


def plot_loss_curves(log_path, output_path):
    """Plot training loss curves from train_log.json."""
    if not os.path.exists(log_path):
        print(f"Warning: {log_path} not found. Skipping loss curves.")
        return

    with open(log_path, "r") as f:
        log_data = json.load(f)

    steps = log_data.get("steps", [])
    if not steps:
        print("Warning: No steps found in train_log.json. Skipping loss curves.")
        return

    g_loss = log_data.get("g_loss", [])
    d_loss = log_data.get("d_loss", [])
    d_real = log_data.get("d_real", [])
    d_fake = log_data.get("d_fake", [])
    gp = log_data.get("gp", [])

    fig, axs = plt.subplots(2, 1, figsize=(10, 10))

    axs[0].plot(steps[:len(g_loss)], g_loss, label="G Loss")
    axs[0].plot(steps[:len(d_loss)], d_loss, label="D Loss")
    axs[0].set_title("Generator & Discriminator Loss")
    axs[0].set_xlabel("Steps")
    axs[0].set_ylabel("Loss")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(steps[:len(d_real)], d_real, label="D(real)")
    axs[1].plot(steps[:len(d_fake)], d_fake, label="D(fake)")
    axs[1].plot(steps[:len(gp)], gp, label="Gradient Penalty")
    axs[1].set_title("Discriminator Components")
    axs[1].set_xlabel("Steps")
    axs[1].set_ylabel("Value")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved loss curves to {output_path}")


def prepare_real_fid_images(data_root, num_images, output_dir, batch_size, num_workers):
    """Save individual real images for FID computation."""
    os.makedirs(output_dir, exist_ok=True)
    
    loader = create_dataloader(
        data_root=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=False,
        max_images=num_images
    )
    
    saved_count = 0
    pbar = tqdm(total=num_images, desc="Saving Real FID images")
    
    for batch in loader:
        batch_01 = denormalize_to_01(batch)
        for i in range(batch_01.size(0)):
            if saved_count >= num_images:
                break
            img = batch_01[i]
            save_path = os.path.join(output_dir, f"{saved_count:06d}.png")
            save_image(img, save_path)
            saved_count += 1
            pbar.update(1)
        if saved_count >= num_images:
            break
            
    pbar.close()
    return saved_count


def prepare_fake_fid_images(checkpoint_path, step, num_images, output_dir, batch_size, device):
    """Save individual fake images for a specific checkpoint."""
    os.makedirs(output_dir, exist_ok=True)
    
    ckpt = load_checkpoint(checkpoint_path, device=device)
    
    G = Generator().to(device)
    G.load_state_dict(ckpt["G"])
    G.eval()
    
    # Deterministic seed per checkpoint step
    set_seed(42 + step)
    
    saved_count = 0
    pbar = tqdm(total=num_images, desc=f"Saving Fake FID images (Step {step})")
    
    with torch.no_grad():
        while saved_count < num_images:
            curr_batch_size = min(batch_size, num_images - saved_count)
            z = torch.randn(curr_batch_size, config.Z_DIM, device=device)
            fake_images = G(z)
            fake_images_01 = denormalize_to_01(fake_images)
            
            for i in range(curr_batch_size):
                save_path = os.path.join(output_dir, f"{saved_count:06d}.png")
                save_image(fake_images_01[i], save_path)
                saved_count += 1
                pbar.update(1)
                
    pbar.close()
    return saved_count


def compute_fid_from_folders(real_dir, fake_dir, device, batch_size=32):
    """Compute FID between two folders of images."""
    if not FID_AVAILABLE:
        return float('nan')
        
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    
    transform = transforms.ToTensor()
    
    def process_folder(folder_path, is_real):
        paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.png')]
        
        for i in tqdm(range(0, len(paths), batch_size), desc=f"FID processing {'real' if is_real else 'fake'}"):
            batch_paths = paths[i:i+batch_size]
            batch_tensors = []
            for p in batch_paths:
                with Image.open(p) as img:
                    img = img.convert("RGB")
                    tensor = transform(img)
                    batch_tensors.append(tensor)
            
            if batch_tensors:
                batch_tensor = torch.stack(batch_tensors).to(device)
                fid.update(batch_tensor, real=is_real)
                
    try:
        process_folder(real_dir, is_real=True)
        process_folder(fake_dir, is_real=False)
        fid_value = fid.compute().item()
        return fid_value
    except Exception as e:
        print(f"Error computing FID: {e}")
        return float('nan')


def main():
    parser = argparse.ArgumentParser(description="Evaluate StyleGAN-v1-lite Checkpoints")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to run directory")
    parser.add_argument("--data_root", type=str, default=config.DATA_ROOT)
    parser.add_argument("--checkpoint", type=str, default="all", help="'latest', 'all', or direct path")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fid_num_images", type=int, default=10000, help="Number of images for FID")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--max_checkpoints", type=int, default=None, help="Cap the number of checkpoints evaluated (useful for debug)")
    parser.add_argument("--skip_fid", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Flag to denote debug run")
    
    args = parser.parse_args()
    
    if args.fid_num_images < 5000:
        args.debug = True
        
    if args.output_dir is None:
        args.output_dir = os.path.join(args.run_dir, "metrics")
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Plot Loss Curves
    train_log_path = os.path.join(args.run_dir, "train_log.json")
    loss_curves_path = os.path.join(args.output_dir, "loss_curves.png")
    plot_loss_curves(train_log_path, loss_curves_path)
    
    # Load steps from log to match values later
    log_data = {}
    if os.path.exists(train_log_path):
        with open(train_log_path, "r") as f:
            log_data = json.load(f)
            
    def get_log_metrics(step):
        steps = log_data.get("steps", [])
        if not steps:
            return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan')
        # Find nearest step
        nearest_idx = min(range(len(steps)), key=lambda i: abs(steps[i] - step))
        return (
            log_data.get("epoch_equiv", [float('nan')] * len(steps))[nearest_idx],
            log_data.get("g_loss", [float('nan')] * len(steps))[nearest_idx],
            log_data.get("d_loss", [float('nan')] * len(steps))[nearest_idx],
            log_data.get("d_real", [float('nan')] * len(steps))[nearest_idx],
            log_data.get("d_fake", [float('nan')] * len(steps))[nearest_idx],
            log_data.get("gp", [float('nan')] * len(steps))[nearest_idx],
        )

    # Collect Checkpoints
    checkpoints_dir = os.path.join(args.run_dir, "checkpoints")
    ckpt_paths = []
    
    if args.checkpoint == "all":
        if os.path.exists(checkpoints_dir):
            for f in os.listdir(checkpoints_dir):
                if f.startswith("step_") and f.endswith(".pt"):
                    ckpt_paths.append(os.path.join(checkpoints_dir, f))
            ckpt_paths.sort(key=lambda x: int(os.path.basename(x).split('_')[1].split('.')[0]))
    elif args.checkpoint == "latest":
        latest_path = os.path.join(checkpoints_dir, "latest.pt")
        if os.path.exists(latest_path):
            ckpt_paths.append(latest_path)
    else:
        if os.path.exists(args.checkpoint):
            ckpt_paths.append(args.checkpoint)
            
    if args.max_checkpoints is not None:
        ckpt_paths = ckpt_paths[:args.max_checkpoints]
        
    print(f"Found {len(ckpt_paths)} checkpoints to evaluate.")
    
    # Prepare Real Images
    fid_real_dir = os.path.join(args.output_dir, "fid_real")
    if not args.skip_fid:
        print(f"Preparing {args.fid_num_images} real images for FID...")
        prepare_real_fid_images(args.data_root, args.fid_num_images, fid_real_dir, args.batch_size, args.num_workers)
        
    results = []
    fid_values = []
    evaluated_steps = []
    
    fid_blocker = None
    if not args.skip_fid and not FID_AVAILABLE:
        fid_blocker = "torchmetrics library missing or failed to import."
        print(f"FID Blocker: {fid_blocker}")

    # Process each checkpoint
    for ckpt_path in ckpt_paths:
        print(f"Evaluating {ckpt_path}...")
        ckpt = load_checkpoint(ckpt_path, device="cpu")
        step = ckpt.get("step", 0)
        epoch_equiv, g_loss, d_loss, d_real, d_fake, gp = get_log_metrics(step)
        
        fid_value = float('nan')
        if not args.skip_fid:
            fid_fake_dir = os.path.join(args.output_dir, f"fid_fake_step_{step}")
            prepare_fake_fid_images(ckpt_path, step, args.fid_num_images, fid_fake_dir, args.batch_size, args.device)
            
            if FID_AVAILABLE:
                print(f"Computing FID for step {step}...")
                fid_value = compute_fid_from_folders(fid_real_dir, fid_fake_dir, args.device, args.batch_size)
                print(f"Step {step} FID: {fid_value}")
                
        results.append({
            "step": step,
            "epoch_equiv": epoch_equiv,
            "fid": fid_value,
            "g_loss": g_loss,
            "d_loss": d_loss,
            "d_real": d_real,
            "d_fake": d_fake,
            "gp": gp,
            "fid_num_images": args.fid_num_images,
            "debug": args.debug
        })
        
        if not math.isnan(fid_value):
            evaluated_steps.append(step)
            fid_values.append(fid_value)
            
    # Save CSV
    csv_path = os.path.join(args.output_dir, "metrics_summary.csv")
    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved metrics summary to {csv_path}")
        
    # Plot FID Curve
    if evaluated_steps and not all(math.isnan(v) for v in fid_values):
        plt.figure(figsize=(8, 6))
        plt.plot(evaluated_steps, fid_values, marker='o', linestyle='-')
        if args.debug:
            plt.title(f"FID Curve (DEBUG - {args.fid_num_images} images)")
        else:
            plt.title("FID Curve")
        plt.xlabel("Steps")
        plt.ylabel("FID (lower is better)")
        plt.grid(True)
        fid_curve_path = os.path.join(args.output_dir, "fid_curve.png")
        plt.savefig(fid_curve_path)
        plt.close()
        print(f"Saved FID curve to {fid_curve_path}")
        
    # JSON Summary
    json_summary = {
        "run_dir": args.run_dir,
        "checkpoints_evaluated": [r["step"] for r in results],
        "fid_num_images": args.fid_num_images,
        "debug_flag": args.debug,
        "outputs": {
            "loss_curves": loss_curves_path,
            "metrics_csv": csv_path,
            "fid_real_dir": fid_real_dir
        }
    }
    if fid_blocker:
        json_summary["errors"] = [fid_blocker]
        
    json_path = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(json_path, "w") as f:
        json.dump(json_summary, f, indent=2)
        
if __name__ == "__main__":
    main()
