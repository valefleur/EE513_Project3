"""Figures for the HDR bracket: every frame with its clipped and dim pixels marked, and a focus check.

Attribution: plot_bracket adapts the bracket figure of Professor James McNames'
14_computational_photography_a.ipynb (part 2, function marked): each exposure shown with gamma
alone, scaled so its own clip level is white, clipped pixels orange and dim pixels blue.
Written with help from Claude Opus 5.5 (Anthropic).
"""
import math
import textwrap

import matplotlib.pyplot as plt
import numpy as np

import my_library.burst_figures as bf
import my_library.hdr as hdr

CLIPPED_RGB = (0.9, 0.5, 0.2)    # notebook A's orange
DIM_RGB = (0.1, 0.45, 0.85)      # notebook A's blue
GAMMA = 2.2
MIN_PANEL_IN = 2.2                # smallest focus panel, inches, so titles fit


def shutter_label(t):
    """Exposure time as a photographer writes it: '1/8000 s' below one second, else '2 s'."""
    return f"1/{1 / t:.0f} s" if t < 1 else f"{t:g} s"


def block_reduce(a, factor, how="mean"):
    """Shrink a 2-D array by an integer factor over factor x factor blocks (edge rows dropped).

    how="mean" for images, how="any" for masks (a block is marked if any pixel in it is), so a
    small clipped light stays visible in a thumbnail.
    """
    h, w = (a.shape[0] // factor) * factor, (a.shape[1] // factor) * factor
    blocks = np.asarray(a)[:h, :w].reshape(h // factor, factor, w // factor, factor)
    return blocks.any(axis=(1, 3)) if how == "any" else blocks.mean(axis=(1, 3))


def green_linear(frame_planes, black, levels):
    """Mean of the two green planes, black removed, scaled so the green clip level is 1."""
    g = (frame_planes[1].astype(np.float32) - black[1] + frame_planes[2] - black[2]) / 2
    return g / (np.mean(levels[1:3]) - np.mean(black[1:3]))


def plot_bracket(planes, frames, levels, black, K, path, thumb_width=400, cols=5, show=False):
    """Save every frame of the bracket as a thumbnail with clipped (orange) and dim (blue) pixels.

    Each panel is the green planes, gamma 1/2.2, scaled so that frame's own clip level is white
    (notebook A, part 2). Clipped: any Bayer plane within hdr.CLIP_MARGIN_DN of its clip level.
    Dim: under hdr.DIM_ELECTRONS electrons per pixel. Titles give the shutter time and both
    percentages, computed at full resolution.

    Returns
    -------
    path
    """
    n = len(planes)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    factor = max(1, planes.shape[-1] // thumb_width)
    fig, axes = plt.subplots(rows, cols, figsize=(2.9 * cols, 2.7 * rows), squeeze=False,
                             constrained_layout=True)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, f, t in zip(axes.ravel(), planes, frames["exposure_s"]):
        clip = hdr.clipped_mask(f, levels)
        dim = hdr.dim_mask(f, black, K, clip)
        rgb = np.repeat(bf.display_map(block_reduce(green_linear(f, black, levels), factor), 0, 1, GAMMA)[..., None],
                        3, axis=2)
        rgb[block_reduce(clip, factor, "any")] = CLIPPED_RGB
        rgb[block_reduce(dim, factor, "any") & ~block_reduce(clip, factor, "any")] = DIM_RGB
        ax.imshow(rgb, interpolation="none")
        ax.set_title(f"{shutter_label(t)}\n{100 * clip.mean():.0f}% clipped, {100 * dim.mean():.0f}% dim",
                     fontsize=9)
    fig.suptitle(f"Bracket, shortest to longest: orange = clipped, blue = under "
                 f"{hdr.DIM_ELECTRONS:g} e- per pixel", fontsize=11)
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_focus_frames(planes, frames, black, levels, K, rect, path, factor=1, ratios=None, cols=5,
                      title="", show=False):
    """Save every frame of the bracket over one fixed window, with clipped and dim pixels marked.

    One window for all frames (tracker Q14), so a frame that lost focus stands out against its
    neighbors. Each panel is scaled to its own clip level with gamma 1/2.2, like plot_bracket;
    clipped blocks orange, dim blocks blue. factor=1 draws one plane pixel (2 x 2 sensor block)
    per data pixel, so the zoom figure is at full resolution. With `ratios` (hdr.focus_ratios),
    each panel's title also gives the sharpness ratio to the next longer frame and its flag.

    Parameters
    ----------
    rect : (row, col, height, width) in sensor pixels.  factor : integer shrink factor.

    Returns
    -------
    path
    """
    sl = (slice(None),) + hdr.sensor_to_plane(rect)
    n = len(planes)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    h, w = planes[0][sl][0].shape
    inch = max(w // factor / 100, MIN_PANEL_IN)   # at least 1 screen pixel per data pixel at dpi 100
    fig, axes = plt.subplots(rows, cols, figsize=(cols * inch + 0.4, rows * (inch * h / w + 0.5) + 0.8),
                             squeeze=False, constrained_layout=True)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (ax, f, t) in enumerate(zip(axes.ravel(), planes, frames["exposure_s"])):
        f = f[sl]
        clip = hdr.clipped_mask(f, levels)
        dim = hdr.dim_mask(f, black, K, clip)
        rgb = np.repeat(bf.display_map(block_reduce(green_linear(f, black, levels), factor), 0, 1, GAMMA)[..., None],
                        3, axis=2)
        c, d = block_reduce(clip, factor, "any"), block_reduce(dim, factor, "any")
        rgb[c] = CLIPPED_RGB
        rgb[d & ~c] = DIM_RGB
        ax.imshow(rgb, interpolation="none")
        label = shutter_label(t)
        if ratios is not None and k < len(ratios):
            r = ratios.iloc[k]
            label += f"\nvs. next: {r['ratio']:.2f} ({r['flag']})" if np.isfinite(r["ratio"]) else "\nvs. next: -"
        ax.set_title(label, fontsize=9)
    title = title or f"Focus check: sensor rows {rect[0]}:{rect[0] + rect[2]}, cols {rect[1]}:{rect[1] + rect[3]}"
    fig.suptitle(textwrap.fill(title + "; orange = clipped, blue = dim", int(12 * cols * inch)), fontsize=10)
    fig.savefig(path, dpi=100)
    if show:
        plt.show()
    plt.close(fig)
    return path
