import torch
import yaml
from src.model import create_model_latent

def init_models(cfg):
    device = torch.device(cfg['device'])
    img_cfg = cfg['model_config']['image_model']
    motion_cfg = cfg['model_config']['motion_model']

    img_model = create_model_latent(
        img_cfg['encoding_config'],
        input_size=img_cfg['input_size'],
        hidden_sizes=img_cfg['hidden_sizes'],
        output_size=img_cfg['output_size'],
        latent_dim=img_cfg['latent_dim'],
        z_hidden_dim=cfg['data']['nt']
    ).to(device)

    motion_model = create_model_latent(
        motion_cfg['encoding_config'],
        input_size=motion_cfg['input_size'],
        hidden_sizes=motion_cfg['hidden_sizes'],
        output_size=motion_cfg['output_size'],
        latent_dim=motion_cfg['latent_dim'],
        z_hidden_dim=cfg['data']['nt']//4
    ).to(device)

    optimizer_img = torch.optim.Adam(
        img_model.parameters(),
        lr=cfg['training']['lr_img_model'],
        betas=tuple(cfg['training']['betas']),
        weight_decay=cfg['training']['weight_decay']
    )
    optimizer_motion = torch.optim.Adam(
        motion_model.parameters(),
        lr=cfg['training']['lr_motion_model'],
        betas=tuple(cfg['training']['betas']),
        weight_decay=cfg['training']['weight_decay']
    )

    return img_model, motion_model, optimizer_img, optimizer_motion