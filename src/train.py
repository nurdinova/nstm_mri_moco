import torch
import os 

from .mr_forward import sense_linop
from .train_utils import temporal_tv_l1, nuclear_norm, normalize_ksp, normalize_img_numpy, motion_xy_smoothness_loss
from .plot_utils import plot_results
import matplotlib.pyplot as plt

def train_models(data, cfg, img_model, motion_model, optimizer_img, optimizer_motion, 
                 loss_fn, do_plot_results=False, img_gt_plot=None, do_save_plots=False):
    
    img_model.train()
    motion_model.train()

    n_iter = cfg['training']['n_iter']
    nx, ny = data.im_size
    nt = data.nt
    nt_batch = data.nt_batch
    device = cfg['device']
    n_batches =  nt // nt_batch

    if img_gt_plot is not None:
        img_gt_txy_np = img_gt_plot.numpy()
        img_gt_txy_np = normalize_img_numpy(img_gt_txy_np)

    if do_save_plots:
        save_dir = cfg['saving']['result_directory'] + '/plots/'
        os.makedirs(save_dir, exist_ok=True)
        
    csm = data.csm.to(device)
    mask_img_xy = data.mask.to(device)
        
    loss_hist, recon_hist, motion_reg_hist, img_reg_hist = [], [], [], []

    for it in range(n_iter):
        data.reset_iterator()       
        scalar = torch.tensor([0.2 + it/(0.8*n_iter)], device=device) # multi-res hash scale

        for batch in range(n_batches):
            
            optimizer_img.zero_grad()
            optimizer_motion.zero_grad()
    
            traj, ksp, dcf, txy_static_coords, txy_coords, t_latent_coords = data.get_training_batch()
    
            traj, ksp, dcf = (
                traj.to(cfg['device']),
                ksp.to(cfg['device']),
                dcf.to(cfg['device'])
            )
    
            motion_pred = motion_model([txy_static_coords, scalar], t_latent_coords)  # (nt_batch*nx*ny, 2)
    
            moving_coords = txy_static_coords.clone()
            moving_coords[:, 1:] += motion_pred
            img_pred = img_model([moving_coords, scalar], t_latent_coords)  # (nt_batch*nx*ny, 2)
    
            img_pred_txy = torch.view_as_complex(img_pred).reshape(nt_batch, nx, ny)
    
            A_operator = sense_linop((nx, ny), csm, traj, dcf)
    
            ksp_pred_tcpr = A_operator(img_pred_txy)
            ksp_pred_norm = normalize_ksp(ksp_pred_tcpr, dims=(-1, -2))
    
            recon_loss = loss_fn(ksp_pred_norm, ksp)
    
            motion_pred_txy = motion_pred.reshape(nt_batch, nx, ny, 2) * mask_img_xy[None, :, :, None]
            img_pred_txy = img_pred_txy * mask_img_xy[None]
    
            motion_reg_loss = motion_xy_smoothness_loss(motion_pred_txy, cfg['regularization']['lamda_motion'], mode='curvature')
            temporal_reg_loss = temporal_tv_l1(img_pred_txy) * cfg['regularization']['lamda_img_s']
            
            loss = recon_loss + motion_reg_loss + temporal_reg_loss
    
            loss.backward()
    
            optimizer_img.step()
            optimizer_motion.step()

            loss_hist.append(loss.item())
            recon_hist.append(recon_loss.item())
            motion_reg_hist.append(motion_reg_loss.item())
            img_reg_hist.append(temporal_reg_loss.item())
            
        if it % 500 == 0:
            print(f"Iter {it}/{n_iter} | Recon Loss: {recon_loss.item():.1e}, \
                 Motion Reg: {motion_reg_loss.item():.1e}, Image Reg {temporal_reg_loss.item():.1e}")

            if do_plot_results:
                img_pred_txy_np, motion_pred_txy_np = [normalize_img_numpy(x.detach().cpu().numpy()) for x in (img_pred_txy, motion_pred_txy)]

                plot_results(img_pred_txy_np, img_gt_txy_np, motion_pred_txy_np, \
                                 save=do_save_plots, save_name=save_dir, indices_plot=None, quiver_step=3)

    print(f'[INFO] Training is done!')
        
    if do_plot_results:
        plt.figure(figsize=(6, 4))
        plt.plot(loss_hist, label='Total Loss')
        plt.plot(recon_hist, label='Recon Loss')
        plt.plot(motion_reg_hist, label='Motion Reg')
        plt.plot(img_reg_hist, label='Image Reg')
        plt.yscale('log')
        plt.xlabel('Iteration')
        plt.legend()
        plt.tight_layout()
        if do_save_plots:
            plt.savefig(f'{save_dir}train_loss.png', dpi=300, transparent=True, bbox_inches='tight')

    return img_model, motion_model