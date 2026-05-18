import argparse
import os
import torch

import config
from dataset import create_dataloader
from stylegan_model import Generator, Discriminator
from utils import gradient_penalty, save_image_grid

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=config.DATA_ROOT)
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Running smoke test on device: {device}")
    
    G = Generator(config.Z_DIM, config.W_DIM, config.MAPPING_LAYERS, config.CHANNELS).to(device)
    D = Discriminator(config.CHANNELS).to(device)
    
    # 1. Fake Generation
    z = torch.randn(4, config.Z_DIM, device=device)
    fake = G(z)
    
    assert fake.shape == (4, 3, 64, 64)
    assert fake.min() >= -1.05 and fake.max() <= 1.05
    assert torch.isfinite(fake).all()
    
    # 2. Discriminator Forward
    score = D(fake)
    assert score.shape in [(4, 1), (4,)]
    assert torch.isfinite(score).all()
    
    # 3. Load one real batch
    loader = create_dataloader(data_root=args.data_root, batch_size=4, max_images=64, num_workers=0)
    real = next(iter(loader)).to(device)
    
    assert real.shape == (4, 3, 64, 64)
    assert real.min() >= -1.05 and real.max() <= 1.05
    
    # 4. Gradient Penalty
    gp = gradient_penalty(D, real, fake.detach(), device=device)
    assert torch.isfinite(gp)
    
    # 5. Save outputs
    os.makedirs(config.RESULTS_DEBUG_DIR, exist_ok=True)
    fake_path = os.path.join(config.RESULTS_DEBUG_DIR, "fake_before_training.png")
    save_image_grid(fake.detach().cpu(), fake_path, nrow=2, normalize_from_m1_1=True)
    
    summary_path = os.path.join(config.RESULTS_DEBUG_DIR, "model_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"device: {device}\n")
        f.write(f"Generator class name: {G.__class__.__name__}\n")
        f.write(f"Discriminator class name: {D.__class__.__name__}\n")
        f.write(f"Generator parameter count: {sum(p.numel() for p in G.parameters())}\n")
        f.write(f"Discriminator parameter count: {sum(p.numel() for p in D.parameters())}\n")
        f.write(f"fake shape: {tuple(fake.shape)}\n")
        f.write(f"fake min/max: {fake.min().item():.4f} / {fake.max().item():.4f}\n")
        f.write(f"D(fake) shape: {tuple(score.shape)}\n")
        f.write(f"gradient penalty value: {gp.item():.4f}\n")
        f.write("smoke test status: PASS\n")
        
    print("Smoke test passed successfully!")

if __name__ == "__main__":
    main()
