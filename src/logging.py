import logging
import os
import torch
from datetime import datetime
from src.inference import inference

def save_results(data, cfg, img_model, motion_model):
    save_dir = cfg['saving']['result_directory'] 
    os.makedirs(save_dir, exist_ok=True)
    
    img_pred, motion_pred = inference(data, cfg, img_model, motion_model)
    
    model_name = cfg['experiment_name']
    model_filename = f'./models/{model_name}_models_checkpoint.pth'
    torch.save({
        'img_model': img_model.state_dict(),
        'motion_model': motion_model.state_dict()
    }, model_filename)
    
    torch.save(img_pred.cpu(), f'{save_dir}img_pred_txy')
    torch.save(motion_pred.cpu(), f'{save_dir}motion_pred_txy')
    print(f'Saved image and motion to {save_dir}')
    print(f'Saved models to {model_filename}')
    
def init_logger(experiment_name: str, save_dir: str = None, log_to_file: bool = True):
    """
    Initialize a logger that prints to console and optionally logs to a file.
    
    Args:
        experiment_name: Name of the experiment (used in log file naming).
        save_dir: Directory to store log files. If None, logs will not be saved.
        log_to_file: Whether to log to file in addition to console.
    
    Returns:
        logging.Logger instance
    """
    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if re-initializing
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    if log_to_file and save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        log_filename = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        fh = logging.FileHandler(os.path.join(save_dir, log_filename))
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.propagate = False
    return logger