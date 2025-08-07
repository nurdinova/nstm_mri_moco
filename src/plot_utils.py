import numpy as np
import matplotlib.pyplot as plt

def show_image(ax, img, title, vmin=0, vmax=1):
    ax.imshow(np.abs(img), cmap='gray', vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis('off')


def show_quiver(ax, motion, title, step=16):
    u = motion[..., 1][::step, ::step]
    v = motion[..., 0][::step, ::step]
    x = np.linspace(0, u.shape[1], 1)
    y = np.linspace(0, u.shape[0], 1)
    ax.quiver(x, y, u, v, color='r', scale=1, angles='xy')
    ax.set_title(title)
    ax.axis('off')


def show_overlay_map(ax, motion, title='', background=None, step=3):
    """
    Overlay displacement field as quiver arrows on a grayscale image.
    
    Args:
        ax: matplotlib axis.
        motion: (H, W, 2) array with [dx, dy] displacements.
        title: optional title.
        background: grayscale image to show under quiver plot.
        step: spacing for quiver arrows.
    """
    h, w = motion.shape[:2]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')

    if background is not None:
        ax.imshow(background, cmap='gray', alpha=0.7)

    dx = motion[..., 0]
    dy = motion[..., 1]

    ax.quiver(
        yy[::step, ::step], xx[::step, ::step],
        dx[::step, ::step], dy[::step, ::step],
        angles='xy', scale_units='xy', scale=1,
        color='yellow', width=0.002
    )

    ax.set_title(title)
    ax.axis('off')

def plot_results(img_moving_pred, img_moving=None, motion_pred=None, 
    save=False, save_name='', 
    indices_plot=None, quiver_step=3):
    """
    Plot motion fields and predicted vs ground truth frame images.

    img_moving_pred : numpy.ndarray, optional
        Estimated temporal images.
        dtype=np.complex64 of shape (nt, nx, ny)
    img_moving : numpy.ndarray, optional
        Reference temporal images.
        dtype=np.complex64 of shape (nt, nx, ny)
    motion_pred : numpy.ndarray, optional 
        Motion fields for all frames.
        dtype=np.float64 of shape (nt, nx, ny)
    """
    vmin, vmax = 0, 1
    nt = img_moving_pred.shape[0]
    idxs_plot = indices_plot or [0, nt // 4, nt // 2, 3 * nt // 4]
    nrows = 2 if img_moving is None else 4

    fig, axs = plt.subplots(nrows, 4, figsize=(15, nrows * 4))

    for i, idx in enumerate(idxs_plot):
        show_overlay_map(
            axs[0, i], motion_pred[ idx],
            title=f"Motion Overlay {idx}",
            background=np.abs(img_moving_pred[idx]),
            step=quiver_step
        )

    for i, idx in enumerate(idxs_plot):
        show_image(axs[1, i], img_moving_pred[idx], f"Predicted Image {idx}", vmin, vmax)

    if img_moving is not None:
        for i, idx in enumerate(idxs_plot):
            show_image(axs[2, i], img_moving[idx], f"Ground Truth {idx}", vmin, vmax)

        for i, idx in enumerate(idxs_plot):
            diff = img_moving[idx] - img_moving_pred[idx]
            show_image(axs[3, i], diff, f"Diff {idx} ×3", vmin, vmax * 0.33)

    plt.tight_layout()
    if save:
        plt.savefig(f"{save_name}_img_motion.png", dpi=300, transparent=True, bbox_inches='tight')
