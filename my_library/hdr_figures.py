"""Figures for the HDR bracket: every frame with its clipped and dim pixels marked, and a focus check.

Attribution: plot_bracket adapts the bracket figure of Professor James McNames'
14_computational_photography_a.ipynb (part 2, function marked): each exposure shown with gamma
alone, scaled so its own clip level is white, clipped pixels orange and dim pixels blue.
Written with help from Claude Opus 5.5 (Anthropic).
"""
import math

import matplotlib.pyplot as plt
import numpy as np

import my_library.burst as bu
import my_library.burst_figures as bf
import my_library.hdr as hdr

CLIPPED_RGB = (0.9, 0.5, 0.2)    # notebook A's orange
DIM_RGB = (0.1, 0.45, 0.85)      # notebook A's blue
GAMMA = 2.2
FOCUS_MIN_E = 100.0             # e- per pixel a comparison frame needs in the focus window
FOCUS_MARGIN = 16                # plane px kept clear of the frame edge by the focus window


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


def focus_check_window(frame_planes, black, levels, size, margin=FOCUS_MARGIN):
    """Top-left (row, col), in plane pixels, of the most detailed unclipped window of one frame.

    bu.find_detail_crop on the frame's green planes scaled to its clip level, so clipped areas
    are excluded and the window lands where this exposure actually shows the scene. If every
    window holds a clipped pixel, find_detail_crop has no valid answer (it returns a corner off
    the frame), so the most detailed window is taken with clipping allowed.
    """
    g = green_linear(frame_planes, black, levels)
    row, col = bu.find_detail_crop(g, size, margin=margin, max_value=0.98)
    h, w = g.shape
    if not (margin <= row <= h - margin - size and margin <= col <= w - margin - size):
        row, col = bu.find_detail_crop(g, size, margin=margin, max_value=np.inf)
    return row, col


def focus_reference_frame(planes, end_index, row, col, size, black, levels, K, min_e=FOCUS_MIN_E):
    """The frame to compare an end frame against: the one farthest from it in exposure that still
    shows the window well (no clipped block in it, median at least `min_e` electrons per pixel).

    Each end frame shows the scene best where no other frame does (the shortest exposure in the
    brightest areas, the longest in the darkest), so the middle frame is usually clipped or pure
    noise there. The farthest usable frame spans the most of the bracket, so a focus change
    anywhere between the two shows up. Falls back to the adjacent frame if none qualifies.

    Returns
    -------
    int, index into planes.
    """
    sl = np.s_[:, row:row + size, col:col + size]
    order = range(len(planes) - 1, -1, -1) if end_index == 0 else range(len(planes))
    for k in order:
        if k == end_index:
            break
        f = planes[k][sl]
        if not hdr.clipped_mask(f, levels).any() and np.median(hdr.electrons_per_pixel(f, black, K)) >= min_e:
            return k
    return 1 if end_index == 0 else len(planes) - 2


def plot_focus_check(planes, frames, black, levels, K, end, path, size=128, show=False):
    """Save the most detailed window of an end frame next to the same window in a reference frame.

    The assignment asks to zoom into one frame from each end of the bracket before trusting it:
    a tap to set exposure can also move the focus. Both panels are in light per second
    (DN above black / Δt), so with focus unchanged they match except for noise; the third panel
    is their difference, where a focus change shows up as edges (noise alone is featureless).
    The reference frame is chosen by focus_reference_frame. Drawn by bf.plot_crop_panels, one
    data pixel per block, shared display window.

    Parameters
    ----------
    end : "first" (shortest exposure) or "last" (longest).
    K : DN per electron, for the reference frame's minimum signal.
    size : window side in plane pixels (each plane pixel is a 2 x 2 Bayer block).

    Returns
    -------
    (row, col, ref) : window in plane pixels, and the reference frame's index.
    """
    i = 0 if end == "first" else len(planes) - 1
    size = min(size, min(planes.shape[-2:]) - 2 * FOCUS_MARGIN)     # small frames (tests, crops)
    row, col = focus_check_window(planes[i], black, levels, size, margin=FOCUS_MARGIN)
    ref = focus_reference_frame(planes, i, row, col, size, black, levels, K)
    rate = [green_linear(planes[k], black, levels) / frames["exposure_s"].iloc[k] for k in (i, ref)]
    names = [f"{end}: {frames['file'].iloc[k]}, {shutter_label(frames['exposure_s'].iloc[k])}" if k == i
             else f"reference: {frames['file'].iloc[k]}, {shutter_label(frames['exposure_s'].iloc[k])}"
             for k in (i, ref)]
    bf.plot_crop_panels(rate, names, row, col, size, path,
                        f"Focus check, {end} frame vs. reference (green, light per second)",
                        window_from=0, diff_pairs=[(0, 1)], diff_labels=[f"{end} minus reference"], show=show)
    return row, col, ref
