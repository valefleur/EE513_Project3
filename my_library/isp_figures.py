"""isp_figures.py -- figures and image files for Project 2 Part A. Plotting only, no measurement.
Written with help from Claude (Anthropic).
"""
from pathlib import Path
import textwrap
import cv2
import matplotlib.pyplot as plt
import numpy as np

import my_library.burst as bu


def save_display(img, path, quality=92):
    """Write a display-referred RGB image in [0, 1] as 8-bit PNG or JPEG (by suffix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in (".jpg", ".jpeg") else []
    cv2.imwrite(str(path), bgr, params)


def crop_grid(panels, row, col, size, path, title, ncols=4):
    """Same crop of several images side by side, each titled (e.g. truth, baseline, ablations).

    Parameters
    ----------
    panels : list of (title, image (H, W, 3) in [0, 1]).
    row, col, size : the crop (pixels of the full images).
    """
    n = len(panels)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.7 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, img) in zip(axes.ravel(), panels):
        ax.imshow(np.clip(img[row:row + size, col:col + size], 0, 1), interpolation="nearest")
        ax.set_title("\n".join(textwrap.wrap(name, 34)), fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def shading_figure(maps, path, title):
    """The four relative-illumination maps (R, G1, G2, B) on one color scale, plus R/G and B/G.

    Each color bar has its own narrow axes (a column of the grid), so all six maps are drawn at the
    same size; attaching a bar to a map's axes would shrink that map relative to its neighbors. A
    spacer column keeps the first bar's tick labels off the next map, and each bar is trimmed to the
    height of the maps it belongs to.
    """
    h, w = maps.shape[1:]
    panel = 2.6                                               # inches per map
    fig = plt.figure(figsize=(6 * panel + 1.2, panel * h / w + 0.9))
    grid = fig.add_gridspec(1, 9, width_ratios=[1, 1, 1, 1, 0.06, 0.22, 1, 1, 0.06], wspace=0.12)
    ax_maps = [fig.add_subplot(grid[0, k]) for k in (0, 1, 2, 3, 6, 7)]
    cax_shading, cax_color = fig.add_subplot(grid[0, 4]), fig.add_subplot(grid[0, 8])
    lo, hi = float(maps.min()), 1.0
    for ax, m, name in zip(ax_maps[:4], maps, bu.RGGB_PLANES):
        im = ax.imshow(m, vmin=lo, vmax=hi, cmap="viridis")
        ax.set_title(f"{name}: corner/center {m[0, 0]:.2f}", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, cax=cax_shading)
    g = (maps[1] + maps[2]) / 2
    for ax, m, name in ((ax_maps[4], maps[0] / g, "R / G"), (ax_maps[5], maps[3] / g, "B / G")):
        im = ax.imshow(m, cmap="coolwarm", vmin=0.85, vmax=1.15)
        ax.set_title(f"{name} (color shading)", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, cax=cax_color)
    fig.suptitle(title, fontsize=10)
    fig.canvas.draw()                                         # imshow's equal aspect sets the maps' height
    for cax, ax in ((cax_shading, ax_maps[3]), (cax_color, ax_maps[5])):
        cax.tick_params(labelsize=8)
        box, bar = ax.get_position(), cax.get_position()
        cax.set_position([bar.x0, box.y0, bar.width, box.height])
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def noise_model_figure(table, fit, path, title):
    """Variance vs. signal per bin with the fitted var = a x + b line (linear units)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(table["signal"], table["variance"], "o", ms=4, label="bins (robust variance)")
    x = np.linspace(0, table["signal"].max() * 1.05, 50)
    ax.plot(x, fit["a"] * x + fit["b"], "-", label=f"fit a = {fit['a']:.3g}, b = {fit['b']:.3g}")
    ax.set_xlabel("signal (fraction of full scale)")
    ax.set_ylabel("noise variance")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def k_vs_iso_figure(table, k_iso64, path, title):
    """Conversion gain against ISO, log-log: per-pixel and block-mean fits, the camera's DNG
    NoiseProfile, and the line K = K(ISO 64) x ISO / 64 that pure analog gain would follow.

    Parameters
    ----------
    table : DataFrame from project2.run_noise_iso (iso, K_1, K_1_sd, K_ref, K_ref_sd, k_ref, K_vendor).
    k_iso64 : float, Project 1's K at ISO 64 (DN/e-).
    """
    t = table.sort_values("iso")
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    iso = np.geomspace(min(64, t["iso"].min()), max(t["iso"].max(), 64) * 1.2, 50)
    ax.plot(iso, k_iso64 * iso / 64, "k--", lw=1, label=f"P1 ISO 64 x ISO/64 ({k_iso64} DN/e-)")
    ax.errorbar(t["iso"], t["K_1"], t["K_1_sd"], fmt="o", ms=5, capsize=3, label="burst, per pixel ($K_1$)")
    ax.errorbar(t["iso"], t["K_ref"], t["K_ref_sd"], fmt="s", ms=4, mfc="none", capsize=3,
                label="burst, k x k block means (k: largest that fits)")
    v = t.dropna(subset=["K_vendor"])
    if len(v):
        ax.plot(v["iso"], v["K_vendor"], "^", ms=6, label="DNG NoiseProfile")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ISO")
    ax.set_ylabel("conversion gain K [DN/e-]")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def loss_figure(losses, floor, path, title, window=50):
    """Training loss per step (light) and its running mean (dark), with the input noise variance.

    `floor` is the loss of doing nothing (the input's noise variance in the network's domain):
    a curve well below it means the network removes noise.
    """
    losses = np.asarray(losses, float)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.semilogy(losses, color="0.75", lw=0.6, label="per step")
    if losses.size >= window:
        ax.semilogy(np.arange(window - 1, losses.size), np.convolve(losses, np.ones(window) / window, "valid"),
                    color="C0", label=f"mean of {window}")
    ax.axhline(floor, color="C3", ls="--", lw=1, label="input noise variance (doing nothing)")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE (stabilized domain)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def detection_figure(image_dir, dets, scenes, versions, path, max_boxes=None):
    """Rows = scenes, columns = versions: the shrunken images Part C detected on, with their boxes.

    Each box is labeled with its class and score; every detection above the threshold is drawn
    unless max_boxes caps it (highest scores first). Images are read from
    image_dir/<scene>_<version>.jpg (version with spaces as underscores), as run_part_c saves them;
    a missing image leaves its cell blank with a note.
    """
    scenes = list(scenes)
    if not scenes:
        return
    fig, axes = plt.subplots(len(scenes), len(versions), figsize=(4.2 * len(versions), 3.3 * len(scenes)),
                             squeeze=False)
    for r, stem in enumerate(scenes):
        for c, v in enumerate(versions):
            ax = axes[r, c]
            ax.axis("off")
            f = Path(image_dir) / f"{stem}_{v.replace(' ', '_')}.jpg"
            if not f.exists():
                ax.set_title(f"{stem}: {v}: image not saved (rerun with --recompute)", fontsize=8)
                continue
            ax.imshow(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
            d = dets[(dets.scene == stem) & (dets.version == v)].sort_values("score", ascending=False)
            if max_boxes is not None:
                d = d.head(max_boxes)
            for b in d.itertuples():
                ax.add_patch(plt.Rectangle((b.x0, b.y0), b.x1 - b.x0, b.y1 - b.y0, fill=False, color="yellow", lw=1.2))
                ax.text(b.x0, b.y0, f"{b.name} {b.score:.2f}", color="black", fontsize=6,
                        bbox=dict(facecolor="yellow", alpha=0.8, pad=0.5, lw=0))
            ax.set_title(f"{stem}: {v} ({int(((dets.scene == stem) & (dets.version == v)).sum())} detections)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
