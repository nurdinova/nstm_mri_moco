import torch

def predict_motion(data, cfg, motion_model, scalar=None):
    """
    Predict full non-rigid motion field using the trained motion model.
    """
    device = cfg['device']
    nx, ny, nt = data.nx, data.ny, data.nt
    nt_batch = data.nt_batch
    n_batches = nt // nt_batch

    motion_pred = torch.zeros((nt, nx, ny, 2), dtype=torch.float32, device=device)

    motion_model.eval()
    data.reset_iterator()
    scalar = scalar or torch.tensor([1.0], device=device)

    with torch.no_grad():
        for _ in range(n_batches):
            _, _, _, coords_static, _, t_latent = data.get_training_batch()

            pred_motion = motion_model([coords_static, scalar], t_latent)
            pred_motion = pred_motion.view(nt_batch, nx, ny, 2)

            b_start = data.current_batch_start - nt_batch
            b_end = data.current_batch_start
            motion_pred[b_start:b_end] = pred_motion

    return motion_pred

def predict_images(data, cfg, img_model, motion_pred, scalar=None):
    """
    Predict complex-valued dynamic images using trained image model and predicted motion.
    """
    device = cfg['device']
    nx, ny, nt = data.nx, data.ny, data.nt
    nt_batch = data.nt_batch
    n_batches = nt // nt_batch

    img_pred = torch.zeros((nt, nx, ny), dtype=torch.complex64, device=device)

    img_model.eval()
    data.reset_iterator()
    scalar = scalar or torch.tensor([1.0], device=device)

    with torch.no_grad():
        for _ in range(n_batches):
            _, _, _, coords_static, _, t_latent = data.get_training_batch()

            b_start = data.current_batch_start - nt_batch
            b_end = data.current_batch_start
            pred_motion = motion_pred[b_start:b_end].view(-1, 2)

            coords_moving = coords_static.clone()
            coords_moving[:, :2] += pred_motion

            pred_img = img_model([coords_moving, scalar], t_latent)
            pred_img = torch.view_as_complex(pred_img).view(nt_batch, nx, ny)

            img_pred[b_start:b_end] = pred_img

    return img_pred

def inference(data, cfg, img_model, motion_model, hash_res_scalar=None):
    """
    Run full inference to predict motion and images from trained models.
    """
    motion_pred = predict_motion(data, cfg, motion_model, hash_res_scalar)
    img_pred = predict_images(data, cfg, img_model, motion_pred, hash_res_scalar)
    return img_pred, motion_pred
