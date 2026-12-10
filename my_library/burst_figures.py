"""burst_figures.py -- figures for the burst-averaging problems (HW7).

Attribution: plot_crop_panels follows the layout idea of crop_figures.plot_crop_comparison,
which itself follows fig_zippering() in make_figures_07.py by Professor James McNames
(EE 513 Lecture 7). No other code here is borrowed. Written with help from Claude (Anthropic).
"""
import matplotlib.pyplot as plt
import numpy as np


def display_map(img, lo, hi, gamma=2.2):
    """Linear light -> display: clip to [lo, hi], rescale to [0, 1], apply 1/gamma.

    The same (lo, hi, gamma) must be used for every panel being compared, or brightness and
    noise differences are partly an artifact of display. Noise below `lo` is clipped (it
    cannot be shown on a gray scale), which is why lo should sit at or below black.
    """
    return np.clip((img - lo) / (hi - lo), 0, 1) ** (1 / gamma)


def plot_crop_panels(images, names, row, col, size, path, title, window_from=-1, diff_pairs=None,
                     diff_labels=None, origin=(0, 0), gamma=2.2, show=False):
    """Save a figure of one crop shown for several images, side by side, with optional difference panels.

    Attribution: layout after crop_figures.plot_crop_comparison / Professor James McNames'
    fig_zippering() (Lecture 7).

    All image panels share the crop, the display window (0.5th to 99.5th percentile of
    images[window_from] inside the crop) and the gamma, drawn nearest-neighbor so each data
    pixel is one block. A thumbnail of images[window_from] marks where the crop sits.
    Each pair (i, j) in `diff_pairs` adds a panel of images[i] - images[j] on a linear gray scale
    centered at mid-gray. ALL difference panels share one scale (the 99.5th percentile of |difference|
    over every difference panel together) so their sizes can be compared by eye, and each title gives
    the RMS of its difference in the crop.

    Parameters
    ----------
    images : list of (H, W) linear-light float arrays, mutually aligned (all the same shape).
    names : list of str, one per image.
    row, col, size : crop's top-left corner and side, in pixels of `images`.
    path : output PNG path.  title : figure title.  gamma : display gamma.  show : plt.show().
    diff_pairs : list of (i, j) index pairs, or None. diff_labels : list of str, one per pair
        (default 'panel i minus panel j', panels numbered from 1).
    origin : (row, col) of images[0][0, 0] in the full image, so the title reports full-image
        coordinates when `images` are slices of a larger image.

    Returns
    -------
    (lo, hi, dmax) : display window in linear-light units, and the shared |difference| scale
    (None when there are no difference panels).
    """
    sl = (slice(row, row + size), slice(col, col + size))
    ref = images[window_from]
    lo, hi = np.percentile(ref[sl], [0.5, 99.5])
    pairs = list(diff_pairs or [])
    diffs = [images[i][sl].astype(np.float64) - images[j][sl] for i, j in pairs]
    labels = diff_labels or [f"panel {i + 1} minus panel {j + 1}" for i, j in pairs]
    n = len(images) + len(pairs)
    pw = 4.2 if n <= 4 else 3.3
    fig = plt.figure(figsize=(1.8 + pw * n, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] + [3] * n)
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(display_map(ref, lo, hi, gamma), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax0.add_patch(plt.Rectangle((col - 0.5, row - 0.5), size, size, fill=False, ec="red", lw=1.5))
    ax0.set_title("where the crop is\n(red box)", fontsize=9)
    ax0.axis("off")
    for k, (img, name) in enumerate(zip(images, names)):
        ax = fig.add_subplot(gs[1 + k])
        ax.imshow(display_map(img[sl], lo, hi, gamma), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    dmax = None
    if diffs:
        dmax = float(np.percentile(np.abs(np.concatenate([d.ravel() for d in diffs])), 99.5)) or 1e-12
        for k, (d, label) in enumerate(zip(diffs, labels)):
            ax = fig.add_subplot(gs[len(images) + 1 + k])
            ax.imshow(0.5 + 0.5 * np.clip(d / dmax, -1, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"difference:\n{label}\nRMS {np.sqrt(np.mean(d ** 2)):.4f}; gray = 0, "
                         f"white/black = +/-{dmax:.4f}", fontsize=9)
            ax.axis("off")
    r0, c0 = origin[0] + row, origin[1] + col
    fig.suptitle(f"{title}\ncrop rows {r0}:{r0 + size}, cols {c0}:{c0 + size} of the green-plane image; "
                 f"linear {lo:.4f}-{hi:.4f} -> gray, gamma {gamma}; same window on every image panel; "
                 "one shared scale on all difference panels", fontsize=10)
    if show:
        plt.show()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return float(lo), float(hi), dmax


def plot_frame_vs_average(frame, average, row, col, size, path, title, gamma=2.2, show=False):
    """Side-by-side crop of a single frame and the burst average (see plot_crop_panels).

    Returns (lo, hi), the display window in linear-light units.
    """
    lo, hi, _ = plot_crop_panels([frame, average], ["single frame", "average of aligned frames"],
                                 row, col, size, path, title, window_from=1, gamma=gamma, show=show)
    return lo, hi
