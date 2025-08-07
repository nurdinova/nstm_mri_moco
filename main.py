import argparse
import yaml
import torch

from src.dataset_loader import load_dataset
from src.train import train_models
from src.model_utils import init_models
from src.train_utils import l2_complex
from src.logging import save_results
from src.inference import inference

def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yml")
    parser.add_argument("--model_config", default="configs/model_config.yml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    with open(args.model_config, "r") as f:
        cfg["model_config"] = yaml.safe_load(f)

    return cfg

def main():
    cfg = load_config()
    
    device = torch.device(cfg['device'])
    torch.cuda.set_device(device)
    print(f"[INFO] Using device: {torch.cuda.current_device()} - {torch.cuda.get_device_name(device)}")

    img_model, motion_model, optimizer_img, optimizer_motion = init_models(cfg)

    data = load_dataset(cfg['data'], device=device)
    data_dir = cfg['data']['data_dir']
    img_txy = torch.load(f'{data_dir}img_moving_txy')
    
    img_model, motion_model = train_models(
        data=data,
        cfg=cfg,
        img_model=img_model,
        motion_model=motion_model,
        optimizer_img=optimizer_img,
        optimizer_motion=optimizer_motion,
        loss_fn=l2_complex,
        do_plot_results=True,
        img_gt_plot=img_txy, 
        do_save_plots=True
    )

    if cfg['saving']['do_save']:
        save_results(data, cfg, img_model, motion_model)

if __name__ == "__main__":
    main()