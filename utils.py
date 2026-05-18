import os
import json
import torch
import torchvision.utils as vutils
import random
import numpy as np

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def denormalize_to_01(images):
    """Convert tensors from [-1, 1] to [0, 1] for visualization/saving."""
    return ((images + 1.0) / 2.0).clamp(0.0, 1.0)

def gradient_penalty(D, real, fake, device=None):
    if device is None:
        device = real.device
    
    batch_size = real.size(0)
    epsilon = torch.rand(batch_size, 1, 1, 1, device=device)
    
    # Interpolate
    x_hat = epsilon * real + (1 - epsilon) * fake
    x_hat.requires_grad_(True)
    
    # Compute D(x_hat)
    d_x_hat = D(x_hat)
    
    # Gradients wrt x_hat
    grad_outputs = torch.ones_like(d_x_hat, device=device)
    gradients = torch.autograd.grad(
        outputs=d_x_hat,
        inputs=x_hat,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    
    # Compute gradient penalty
    gradients = gradients.view(batch_size, -1)
    grad_norm = gradients.norm(2, dim=1)
    gp = ((grad_norm - 1) ** 2).mean()
    
    return gp

def save_image_grid(tensor, path, nrow=8, normalize_from_m1_1=True):
    ensure_dir(os.path.dirname(path))
    if normalize_from_m1_1:
        tensor = denormalize_to_01(tensor)
    vutils.save_image(tensor, path, nrow=nrow)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_json(data, path):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def save_checkpoint(path, step, epoch_equiv, images_seen, G, D, opt_G, opt_D, config_dict, log_dict, z_fixed_path):
    ensure_dir(os.path.dirname(path))
    torch.save({
        "step": step,
        "epoch_equiv": epoch_equiv,
        "images_seen": images_seen,
        "G": G.state_dict(),
        "D": D.state_dict(),
        "opt_G": opt_G.state_dict(),
        "opt_D": opt_D.state_dict(),
        "config": config_dict,
        "train_log": log_dict,
        "z_fixed_path": z_fixed_path
    }, path)

def load_checkpoint(path, device='cpu'):
    return torch.load(path, map_location=device)
