import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional
import sigpy as sp

# from torchkbnufft import KbNufft
import torch.fft as fft_torch

def fft(x, dim=None, norm='ortho'):
    """Matches Sigpy's fft, but in torch"""

    x = fft_torch.ifftshift(x, dim=dim)
    x = fft_torch.fftn(x, dim=dim, norm=norm)
    x = fft_torch.fftshift(x, dim=dim)
    return x

def ifft(x, dim=None, norm='ortho'):
    """Matches Sigpy's fft adjoint, but in torch"""
    x = fft_torch.ifftshift(x, dim=dim)
    x = fft_torch.ifftn(x, dim=dim, norm=norm)
    x = fft_torch.fftshift(x, dim=dim)
    return x

class linop(nn.Module):
    """
    Generic linop
    """

    def __init__(self, ishape, oshape):
        super().__init__()
        self.ishape = ishape
        self.oshape = oshape
    
    def forward(self, *args):
        raise NotImplementedError


class sense_linop(linop):
    """
    SENSE linear operator for groged (gridded non-cartesian) forward model, with optional dynamic trj/dcf.
    """

    def __init__(
        self,
        im_size: tuple,
        mps: torch.Tensor,
        trj: torch.Tensor,
        dcf: torch.Tensor,
        do_reduce_time: bool = False,
        dynamic_mode: bool = False
    ):
        """
        Args:
            im_size: (nx, ny)
            mps: (nc, nx, ny) coil sensitivity maps (complex64)
            trj: (nt, readout, spokes, 2) integer grid coords
            dcf: (nt, readout, spokes) density compensation factors
            do_reduce_time: if True, sum across time in forward
            dynamic_mode: if True, allow passing new trj/dcf in forward()

        Note:
            The k-space coordinates are cartesian, but chose to work with 
            coordinates to save memory for cases where a few spokes/frame.
        """
        assert mps.is_complex(), "mps must be complex64"
        assert trj.shape[0] == dcf.shape[0], "time dim mismatch"

        nc = mps.shape[0]
        nt, nr, ns, _ = trj.shape
        ishape = im_size
        oshape = (nt, nc, nr, ns)

        super().__init__(ishape, oshape)

        self.im_size = im_size
        self.mps = mps
        self.do_reduce_time = do_reduce_time
        self.dynamic_mode = dynamic_mode

        if not dynamic_mode:
            self.trj = trj
            self.dcf = dcf

    def forward(
        self,
        img: torch.Tensor,
        trj: torch.Tensor = None,
        dcf: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Forward model:
            img: (nt, nx, ny) complex image frames
            trj: optional (nt, spokes, readout, 2)
            dcf: optional (nt, spokes, readout)
        Returns:
            ksp: (nt, nc, spokes, readout)
        """
        nt, nx, ny = img.shape
        nc = self.mps.shape[0]

        # Use stored or passed-in traj/dcf
        if self.dynamic_mode:
            assert trj is not None and dcf is not None, \
                "dynamic_mode=True requires trj and dcf passed to forward()"
            crds_mtr = trj
            dcf_mtr = dcf
        else:
            crds_mtr = self.trj
            dcf_mtr = self.dcf

        Sx = img[:, None, ...] * self.mps[None, ...]
        
        FSx = fft(Sx, dim=(-2, -1))  # (nt, nc, nx, ny)

        crds_mtr = crds_mtr.reshape(nt, -1, 2).long()
        dcf_mtr = dcf_mtr.reshape(nt, -1)

        t_idx = torch.arange(nt, device=FSx.device)[:, None]
        x_idx = crds_mtr[..., 0]
        y_idx = crds_mtr[..., 1]
        sampled = FSx[t_idx, :, x_idx, y_idx]  # (nt, npts, nc)

        sampled = sampled * torch.sqrt(dcf_mtr)[..., None]

        ksp = sampled.permute(0, 2, 1).reshape(nt, nc, *self.oshape[2:])

        if self.do_reduce_time:
            ksp = ksp.sum(dim=0)

        return ksp


def do_sense_recon_np(ksp, traj, dcf, mps, max_iter=20, device=sp.Device(-1)):
    """
    Perform classical multi-time SENSE reconstruction on NumPy inputs.

    Parameters
    ----------
    ksp : np.ndarray
        K-space data of shape (readout, spokes, ), complex64.
    traj : np.ndarray
        Non-Cartesian trajectory of shape (nt, nk, nr, 2), normalized to [-0.5, 0.5).
    dcf : np.ndarray
        Density compensation factors of shape (nt, nk, nr), float32 or complex64.
    mps : np.ndarray
        Coil sensitivity maps of shape (nc, nx, ny), complex64.
    max_iter : int
        Maximum iterations for linear least squares solver.
    device : sp.Device
        SigPy device, default = CPU (sp.Device(-1)).

    Returns
    -------
    img_sense_txy : np.ndarray
        Reconstructed images of shape (nt, nx, ny), complex64.
    """

    nt, nk, nr, nc = ksp.shape
    nc_mps, nx, ny = mps.shape
    assert nc == nc_mps, "Coil count mismatch between k-space data and sensitivity maps."

    # Place measurements on Cartesian grid
    mask_xyt = np.zeros((nx, ny, nt), dtype=np.complex64)
    ksp_tcxy = np.zeros((nt, nc, nx, ny), dtype=np.complex64)
    dcf_xy = np.zeros((nx, ny), dtype=np.complex64)

    for t in range(nt):
        coords = traj[t].reshape(-1, 2) * nx + nx // 2 - 1
        coords = np.round(coords).astype(int)

        dcf_flat = dcf[t].reshape(-1).astype(np.complex64)
        mask_xyt[coords[:, 0], coords[:, 1], t] = np.sqrt(dcf_flat)

        ksp_tcxy[t, :, coords[:, 0], coords[:, 1]] = (
            ksp[t].reshape(-1, nc) * np.sqrt(dcf_flat)[:, None]
        )

        dcf_xy[coords[:, 0], coords[:, 1]] = dcf_flat

    mask_sense = np.transpose(mask_xyt, (2, 0, 1))
    ksp_sense = ksp_tcxy

    img_sense_txy = np.zeros((nt, nx, ny), dtype=np.complex64)
    for t in range(nt):
        with device:
            ksp_dev = sp.to_device(ksp_sense[t], device)
            mps_dev = sp.to_device(mps, device)
            weight_dev = sp.to_device(mask_sense[t] * np.sqrt(dcf_xy), device)

            A = sp.mri.linop.Sense(mps_dev, coord=None, weights=weight_dev)
            img_dev = sp.app.LinearLeastSquares(A, ksp_dev, show_pbar=False, max_iter=max_iter).run()

            img_sense_txy[t] = sp.to_device(img_dev, -1)  # back to NumPy CPU

    return img_sense_txy
