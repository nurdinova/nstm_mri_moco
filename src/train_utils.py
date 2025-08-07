import numpy as np
import torch

import torch.nn.functional as F
import sigpy as sp
import sigpy.mri

def l2_complex(x, y):
    return F.mse_loss(torch.view_as_real(x), torch.view_as_real(y))
    
def temporal_tv_l1(d):
    # d: (nt, nx, ny)
    return torch.mean(torch.abs(d[1:] - d[:-1]))

def nuclear_norm(d):
    # Flatten each (nx, ny) frame into a vector → shape (nt, nx*ny)
    nt, nx, ny = d.shape
    d_flat = d.view(nt, -1)  # shape: (nt, nx*ny)
    U, S, Vh = torch.linalg.svd(d_flat, full_matrices=False)
    return torch.sum(S)  

def regularization_loss(d, lambda_s=1e-3, lambda_l=1e-2):
    tv_term = temporal_tv_l1(d)
    nuclear_term = nuclear_norm(d)
    return lambda_s * tv_term + lambda_l * nuclear_term

def normalize_ksp(x, dims):
    # return x / (torch.amax(torch.abs(x), dim=dims, keepdim=True) + 1e-10)
    return x / (torch.sqrt(torch.mean(torch.abs(x)**2, dim=dims, keepdim=True)) + 1e-10)

def motion_xy_smoothness_loss(pred_non_rigid_motion, lambda_smooth=1e-3, mode='curvature'):
    """
    Regularize spatial smoothness of predicted non-rigid motion field (x,y only).

    Parameters
    ----------
    pred_non_rigid_motion : torch.Tensor
        Shape (nx, ny, nt, 2), displacement field in x/y for each time.
    lambda_smooth : float
        Weight for smoothness penalty.
    mode : str
        'gradient'  -> First-order smoothness penalty  (∥∇u∥²)
        'curvature' -> Second-order curvature penalty (∥∇²u∥²)
    
    Returns
    -------
    torch.Tensor
        Scalar smoothness loss.
    """

    # (nx, ny, nt, 2) → (1, 2, nt, nx, ny) for convolution
    motion = pred_non_rigid_motion.permute(3, 2, 0, 1).unsqueeze(0)

    if mode == 'gradient':
        # First-order derivatives in x, y
        dx = motion[..., 1:, :, :] - motion[..., :-1, :, :]
        dy = motion[..., :, 1:, :] - motion[..., :, :-1, :]
        loss = (dx**2).mean() + (dy**2).mean()

    elif mode == 'curvature':
        # Second-order derivatives in x, y (discrete Laplacian)
        dx2 = motion[..., 2:, :, :] - 2 * motion[..., 1:-1, :, :] + motion[..., :-2, :, :]
        dy2 = motion[..., :, 2:, :] - 2 * motion[..., :, 1:-1, :] + motion[..., :, :-2, :]
        loss = (dx2**2).mean() + (dy2**2).mean()

    else:
        raise ValueError("mode must be 'gradient' or 'curvature'")

    return lambda_smooth * loss


def normalize_img_numpy(x):
    return x / (np.max(np.abs(x)) + 1e-8)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

def check_gradients(named_models):
    any_missing = False
    print("\n=== Gradient Check ===")
    for model_name, model in named_models:
        for name, param in model.named_parameters():
            if param.requires_grad:
                if param.grad is None:
                    print(f"\u274C {model_name}.{name}: No gradient!")
                    any_missing = True
                else:
                    print(f"\u2705 {model_name}.{name}: grad norm = {param.grad.norm():.2e}")
    if any_missing:
        raise RuntimeError("One or more parameters did not receive gradients.")
