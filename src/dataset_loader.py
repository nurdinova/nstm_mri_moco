import os
import torch
from .train_utils import normalize_ksp

def build_coordinate_grids(nx, ny, nt, nt_batch=None, device='cpu'):
    """
    Create spatial-temporal coordinate grids for INR input, and bathc along time.

    Args:
        nx, ny: image dimensions
        nt: total number of time frames
        nt_batch: number of frames per batch (optional)
        device: torch device

    Returns:
        txy_static_coords: (nt_batch, nx, ny, 3) static coords with t=0
        txy_coords: (nt, nx, ny, 3) coord grid batched along time
    """
    nt_batch = nt_batch or nt
    nb = nt // nt_batch # divisible by design

    xx, yy = torch.meshgrid(
        torch.linspace(0, 1, nx, device=device),
        torch.linspace(0, 1, ny, device=device),
        indexing='ij'
    )
    xy_coords = torch.stack([xx, yy], dim=-1)  # (nx, ny, 2)
    t_coords = torch.linspace(0, 1, nt, device=device)

    txy_static_coords = torch.zeros((nt_batch, nx, ny, 3), device=device)
    txy_static_coords[..., 1:] = xy_coords.unsqueeze(0).expand(nt_batch, -1, -1, -1)
    # first coord stays zero for t=0

    txy_coords = torch.cat(
        [
            t_coords[:, None, None, None].expand(-1, nx, ny, 1),          # (nt, nx, ny, 1)
            xy_coords[None, :, :, :].expand(nt, -1, -1, -1)         # (nt, nx, ny, 2)
        ], dim=-1
    )  
    
    t_latent_coords = t_coords[:, None, None].expand(-1, nx, ny).contiguous()

    return txy_static_coords, txy_coords, t_latent_coords
    
class ReconDataset:
    def __init__(self, cfg_data, device='cpu'):
        """
        Load MRI k-space, trajectory, coil sensitivity maps, and DCF
        from torch-saved tensors, then reshape into time-frame batches.
        Generates txy-coordinate grids for INR inputs.

        Note: ksp, traj, dcf and sens stay on host, while coordinates will be on device already.
        """
        self.data_dir = cfg_data['data_dir']
        self.n_views_frame = cfg_data['n_views_frame']
        self.nt = cfg_data['nt']
        self.nt_batch = cfg_data.get('nt_batch') or self.nt
        self.current_batch_start = 0
        self.device = device

        # Load raw data
        self.ksp = torch.load(os.path.join(self.data_dir, "ksp_rpc"))  # (readout, spokes, coils)
        self.traj = torch.load(os.path.join(self.data_dir, "trj_rpk")) # scaled to [-0.5, 0.5]
        self.csm = torch.load(os.path.join(self.data_dir, "sens_cxy")) # (coil, x, y)
        self.dcf = torch.load(os.path.join(self.data_dir, "dcf_rp"))

        print(f"Loaded ksp {self.ksp.dtype}, traj {self.traj.dtype}, csm {self.csm.dtype}, dcf {self.dcf.dtype}")

        # normalize csm 
        self.csm = self.csm / (torch.max(torch.abs(self.csm)) + 1e-8)
        mask_img_txy = torch.abs(self.csm) > 0.001
        self.mask = mask_img_txy.to(torch.bool).prod(dim=0)
        
        # Reshape into (readout, frames, spokes/frame, coils)
        nr, n_views, nc = self.ksp.shape
        n_frames = n_views // self.n_views_frame
        n_views_to_use = n_frames * self.n_views_frame
        views_to_use = slice(0, n_views_to_use)

        traj = self.traj[:, views_to_use, :].reshape((nr, n_frames, self.n_views_frame, 2))
        ksp = self.ksp[:, views_to_use, :].reshape((nr, n_frames, self.n_views_frame, nc))
        dcf = self.dcf[:, views_to_use].reshape((nr, n_frames, self.n_views_frame))

        # Permute to frame-major order: (frames, coils, readout, spokes)
        self.traj = traj.permute(1, 0, 2, 3)
        self.ksp = ksp.permute(1, 3, 0, 2)
        self.dcf = dcf.permute(1, 0, 2).to(torch.complex64)

        # Image size from coils 
        self.nx, self.ny = self.csm.shape[1:]
        self.im_size = (self.nx, self.ny)

        # preprocess -  consistent with train
        self.traj = self.traj * self.nx + self.nx // 2 - 1
        self.ksp = self.ksp * torch.sqrt(self.dcf)[:, None]
        self.ksp = normalize_ksp(self.ksp, dims=(-1, -2))
        
        # Precompute txy-coordinate grids
        self.txy_static_coords, self.txy_coords, self.t_latent_coords = build_coordinate_grids(
            self.nx, self.ny, self.nt, self.nt_batch or self.nt, device=device
        )
        
    def reset_iterator(self):
        """Reset sequential batch index to start of dataset."""
        self.current_batch_start = 0
        
    def get_training_batch(self):
        """
        Sequentially returns the next batch of
        (traj, ksp, dcf, xy0_coords, xyt_coords).
        """
        nt_total = self.ksp.shape[0]
        nt_batch = self.nt_batch or nt_total

        start_t = self.current_batch_start
        end_t = start_t + nt_batch

        if end_t > nt_total:
            raise IndexError(f'Accessing beyond the data arrays at {end_t}')

        traj_b = self.traj[start_t:end_t].to(self.device)
        ksp_b = self.ksp[start_t:end_t].to(self.device)
        dcf_b = self.dcf[start_t:end_t].to(self.device)

        xy0_b = self.txy_static_coords.view(-1, 3)
        xyt_b = self.txy_coords[start_t:end_t, ...].view(-1, 3)
        t_b = self.t_latent_coords[start_t:end_t].view(-1, 1)

        self.current_batch_start += nt_batch

        return traj_b, ksp_b, dcf_b, xy0_b, xyt_b, t_b
        
def load_dataset(cfg_data, device='cpu'):
    return ReconDataset(cfg_data, device=device)


