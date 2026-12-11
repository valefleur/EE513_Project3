"""Figures for the HDR bracket: frames with clipped and dim pixels marked, focus check, crop
locations, and the bracket linearity check.

Attribution: adapted from Professor James McNames' 14_computational_photography_a.ipynb (EE 513,
Portland State University, Fall 2026): plot_bracket and plot_focus_frames from part 2 (function
marked: each exposure shown with gamma alone, scaled so its own clip level is white, clipped
pixels orange and dim pixels blue); plot_radiance from part 3; plot_tonemap from part 4;
plot_fusion and plot_fusion_crops from part 6; plot_methods_grid from part 7.
Written with help from Claude Opus 5.5 (Anthropic).
"""
import math
import textwrap

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import my_library.burst as bu
import my_library.burst_figures as bf
import my_library.hdr as hdr
import psu_imaging as psu   # Prof. James McNames: plot colors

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


def plot_bracket(planes, frames, levels, black, K, path, thumb_width=400, cols=5, show=False, clipped=None):
    """Save every frame of the bracket as a thumbnail with clipped (orange) and dim (blue) pixels.

    Each panel is the green planes, gamma 1/2.2, scaled so that frame's own clip level is white
    (Prof. James McNames' notebook A, part 2).
    Clipped: any Bayer plane at or above hdr.clip_threshold.
    Dim: under hdr.DIM_ELECTRONS electrons per pixel. Titles give the shutter time and both
    percentages, computed at full resolution. `clipped`: optional (N, h, w) masks
    (hdr.ladder_clipped_masks); default hdr.clipped_mask per frame.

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
    for k, (ax, f, t) in enumerate(zip(axes.ravel(), planes, frames["exposure_s"])):
        clip = hdr.clipped_mask(f, levels, black) if clipped is None else clipped[k]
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
    clipped blocks orange, dim blocks blue (Prof. James McNames' marked, notebook A, part 2).
    factor=1 draws one plane pixel (2 x 2 sensor block) per data pixel, so the zoom figure is
    at full resolution. With `ratios` (hdr.focus_ratios), each panel's title also gives the
    sharpness ratio to the next longer frame and its flag.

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
        clip = hdr.clipped_mask(f, levels, black)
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
            label += f"\nvs. next: {r['ratio']:.2f} ({r['flag']})" if not np.isnan(r["ratio"]) else "\nvs. next: -"
        ax.set_title(label, fontsize=9)
    title = title or f"Focus check: sensor rows {rect[0]}:{rect[0] + rect[2]}, cols {rect[1]}:{rect[1] + rect[3]}"
    fig.suptitle(textwrap.fill(title + "; orange = clipped, blue = dim", int(12 * cols * inch)), fontsize=10)
    fig.savefig(path, dpi=100)
    if show:
        plt.show()
    plt.close(fig)
    return path


def rough_rgb(frame_planes, black, white_level, factor=1, wb_from=None):
    """A quick color picture of one frame, for locating crops only (not the ISP).

    R, mean of the two greens, and B, each above black, shrunk by `factor`; gray-world white
    balance (each channel scaled so its mean over unclipped pixels matches green's), scaled so
    this picture's own 99.5th percentile is white, gamma 1/2.2. `wb_from` reuses the gains from
    another call so a crop's colors match its overview.

    Returns
    -------
    (rgb float array (h, w, 3) in [0, 1], gains (3,))
    """
    f = np.asarray(frame_planes, np.float32)
    ch = np.stack([f[0] - black[0], (f[1] - black[1] + f[2] - black[2]) / 2, f[3] - black[3]])
    ok = ~hdr.clipped_mask(frame_planes, np.full(4, float(white_level)), black)
    gains = wb_from if wb_from is not None else np.array(
        [ch[1][ok].mean() / max(ch[c][ok].mean(), 1e-6) for c in range(3)])
    rgb = np.stack([block_reduce(ch[c] * gains[c], factor) for c in range(3)], axis=-1)
    top = np.percentile(rgb, 99.5)
    return np.clip(rgb / max(top, 1e-6), 0, 1) ** (1 / GAMMA), gains


def plot_crop_locations(planes, frames, black, white_level, crops, out_dir, overview_index, crop_index, prefix="",
                        thumb_width=900, show=False):
    """Where each crop sits in the frame, and what is inside it, so crop numbers can be adjusted.

    Writes crop_overview.png (every crop outlined on one frame) and crop_<name>.png per crop: the
    frame with that crop outlined, and the crop itself at full plane resolution. Colors are a
    rough gray-world balance (rough_rgb), for locating things only.

    Parameters
    ----------
    crops : dict name -> (row, col, height, width) in sensor pixels.
    overview_index : frame drawn as the overview.  crop_index : dict name -> frame drawn in the crop.

    Returns
    -------
    list of paths written.
    """
    factor = max(1, planes.shape[-1] // thumb_width)
    ov, gains = rough_rgb(planes[overview_index], black, white_level, factor)
    scale = 2 * factor                                  # sensor px per overview px
    colors = plt.cm.tab10(np.arange(len(crops)) % 10)
    t_ov = shutter_label(frames["exposure_s"].iloc[overview_index])

    def outline(ax, highlight=None):
        ax.imshow(ov, interpolation="none")
        for (name, (r, c, h, w)), col in zip(crops.items(), colors):
            if highlight is not None and name != highlight:
                continue
            ax.add_patch(Rectangle((c / scale, r / scale), max(w / scale, 2), max(h / scale, 2),
                                   fill=False, ec=col, lw=1.6))
            ax.text(c / scale, r / scale - 4, name, color=col, fontsize=8, va="bottom",
                    bbox=dict(fc="black", alpha=0.5, lw=0, pad=1))
        ax.axis("off")

    paths = []
    fig, ax = plt.subplots(figsize=(ov.shape[1] / 100 + 0.2, ov.shape[0] / 100 + 0.6), constrained_layout=True)
    outline(ax)
    ax.set_title(textwrap.fill(f"Crop locations on {frames['file'].iloc[overview_index]} ({t_ov}); sensor "
                               "coordinates in project3.py. Rough color, for locating only.",
                               max(40, int(ov.shape[1] / 6.5))), fontsize=9)
    paths.append(out_dir / f"{prefix}crop_overview.png")
    fig.savefig(paths[-1], dpi=100)
    plt.close(fig)

    for name, rect in crops.items():
        k = crop_index[name]
        f = planes[k][(slice(None),) + hdr.sensor_to_plane(rect)]
        crop, _ = rough_rgb(f, black, white_level, 1, wb_from=gains)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True,
                                 gridspec_kw=dict(width_ratios=[ov.shape[1] / ov.shape[0], max(crop.shape[1] / crop.shape[0], 0.3)]))
        outline(axes[0], highlight=name)
        axes[0].set_title(f"Where: sensor rows {rect[0]}:{rect[0] + rect[2]}, cols {rect[1]}:{rect[1] + rect[3]} "
                          f"(overview {t_ov})", fontsize=9)
        axes[1].imshow(crop, interpolation="none")
        axes[1].axis("off")
        axes[1].set_title(f"{name}: {frames['file'].iloc[k]}, {shutter_label(frames['exposure_s'].iloc[k])}, "
                          f"{f.shape[1]} x {f.shape[2]} plane px (1 per 2 x 2 block), own brightness scale",
                          fontsize=9)
        slug = "".join(ch if ch.isalnum() else "_" for ch in name)
        paths.append(out_dir / f"{prefix}crop_{slug}.png")
        fig.savefig(paths[-1], dpi=110)
        if show:
            plt.show()
        plt.close(fig)
    return paths


def _caption(fig, text):
    """Explanation under a figure, wrapped to its width."""
    width = int(fig.get_figwidth() * 13)
    fig.text(0.01, 0.005, textwrap.fill(text, width), fontsize=8.5, va="bottom", ha="left")


def plot_linearity(levels_df, res, names, n_pixels, K, read_e, out_dir, min_dn=20.0, tol=0.01, corr_sum=1.0, prefix="",
                   show=False):
    """Two figures for the bracket linearity check, one panel per patch.

    linearity_loglog.png: signal above black vs. exposure time on log-log axes. A linear sensor is
    a straight line of slope 1 (the dashed line is the fit's line through the origin, k t, from
    res["slope0"]: weighted if analyze_curves was given a noise model).
    Filled points were fitted; hollow points were fitted but are under 1% of the span, so the
    exponent ignores them; crosses were excluded (over 0.9 of the span or clipped pixels).

    linearity_error.png: each point's relative error from that line, 100 (s / (k t) - 1) %, for
    points at least `min_dn` above black (dimmer points are mostly noise). Error bars are the
    expected 1-sigma noise of the patch mean from the photon transfer model,
    sqrt((K s + (K read_e)^2) S / n_pixels) / s, with S = `corr_sum` the share of per-pixel variance
    that survives averaging over the patch (noise_measurement.correlation_sum; 1 = independent
    noise). The band is the +/- `tol` verdict threshold.

    Parameters
    ----------
    levels_df : from hdr.bracket_patch_levels.  res : from linearity_test.analyze_curves.
    names : patch names by index.  n_pixels : pixels per patch and green plane, by index.
    K, read_e : noise model (per pixel).  out_dir : Path.  corr_sum : S, see above.

    Returns
    -------
    [loglog path, error path]
    """
    n = len(names)
    colors = {0: psu.PSU_BLUE, 1: psu.PSU_WARM}
    fig1, ax1 = plt.subplots(1, n, figsize=(4.6 * n, 4.8), squeeze=False)
    fig2, ax2 = plt.subplots(1, n, figsize=(4.6 * n, 4.6), squeeze=False)
    for p in range(n):
        a1, a2 = ax1[0, p], ax2[0, p]
        for green in (0, 1):
            d = levels_df[(levels_df["patch"] == p) & (levels_df["green"] == green)].sort_values("exposure_s")
            span = float(d["saturation_dn"].iloc[0] - d["black_dn"].iloc[0])
            t, s = d["exposure_s"].to_numpy(), d["level"].to_numpy() * span
            used = (d["level"] <= 0.9).to_numpy() & (d["clip_frac"] <= 1e-3).to_numpy()
            # The fit's own (weighted) through-origin slope, so the plot shows what was fitted.
            rr = res[(res["patch"] == p) & (res["green"] == green)]
            k0 = float(rr["slope0"].iloc[0]) * span if "slope0" in rr and len(rr) else np.nan
            k = k0 if np.isfinite(k0) else (float(s[used] @ t[used] / (t[used] @ t[used])) if used.any() else np.nan)
            col = colors[green]
            bright = used & (s > 0.01 * span)
            lab = f"G{green + 1}"
            a1.loglog(t[bright], s[bright], "o", color=col, ms=5, label=f"{lab} fitted")
            a1.loglog(t[used & ~bright & (s > 0)], s[used & ~bright & (s > 0)], "o", mfc="none", color=col, ms=5,
                      label=f"{lab} under 1% of span")
            if (~used).any():
                a1.loglog(t[~used], np.clip(s[~used], 0.1, None), "x", color=col, ms=6, label=f"{lab} excluded")
            if np.isfinite(k) and green == 0:
                tt = np.array([t.min(), t.max()])
                a1.loglog(tt, k * tt, "k--", lw=0.9, label="k t (slope 1)")
            ok = used & (s >= min_dn)
            if ok.any() and np.isfinite(k):
                err = 100 * (s[ok] / (k * t[ok]) - 1)
                sd = 100 * np.sqrt((K * s[ok] + (K * read_e) ** 2) * corr_sum / n_pixels[p]) / s[ok]
                a2.errorbar(t[ok] * (1.04 if green else 0.96), err, yerr=sd, fmt="o", color=col, ms=4, capsize=2,
                            label=lab)
        a1.axhline(min_dn, color="0.5", lw=0.8, ls=":")
        a1.text(a1.get_xlim()[0] * 1.2, min_dn * 1.15, f"{min_dn:g} DN", color="0.4", fontsize=7)
        a1.axhline(0.9 * span, color="0.5", lw=0.8, ls="-.")
        r = res[(res["patch"] == p) & (res["green"] == 0)].iloc[0]
        verdict = str(r["verdict"]).split(":")[0]
        exp_txt = (f"exponent {r['exponent']:.3f} [{r['exponent_lo']:.3f}, {r['exponent_hi']:.3f}]"
                   if np.isfinite(r.get("exponent", np.nan)) else "no exponent (too dim)")
        a1.set(title=f"{names[p]} (G1): {exp_txt}\n{verdict}", xlabel="exposure time (s)",
               ylabel="signal above black (DN)")
        a1.title.set_fontsize(9)
        a1.legend(fontsize=7, loc="upper left")
        a2.axhspan(-100 * tol, 100 * tol, color="0.9", zorder=0)
        a2.axhline(0, color="k", lw=0.8)
        a2.set_xscale("log")
        shown = np.unique(levels_df.loc[(levels_df["patch"] == p) & (levels_df["level"] * span >= min_dn),
                                        "exposure_s"])
        a2.set_xticks(shown, [shutter_label(x) for x in shown], rotation=45, fontsize=7)
        a2.xaxis.set_minor_locator(plt.NullLocator())
        a2.set(title=f"{names[p]}: points at least {min_dn:g} DN above black", xlabel="exposure time (s)",
               ylabel="error from k t (% of the point's own value)")
        a2.title.set_fontsize(9)
        a2.legend(fontsize=7)
    fig1.suptitle("Is signal proportional to exposure time? (log-log: linear = slope 1)", fontsize=11)
    _caption(fig1, "Each point is one frame's mean signal over the patch, for the two green planes (they "
                   "overlap). Dashed: the best line through the origin, signal = k t, which is slope 1 on "
                   "log-log axes; bending away from it means a tone curve or a wrong black level. Filled: "
                   "fitted. Hollow: fitted, but under 1% of the span, so not used for the exponent. Crosses: "
                   "excluded (over 0.9 of the span, the dash-dot line, or clipped pixels). Dotted: the "
                   f"{min_dn:g} DN floor of the error plot. Title: log-log slope with its bootstrap 95% CI, and "
                   "linearity_test.py's verdict.")
    _caption(fig2, "Relative error of each frame from the line through the origin, for frames at least "
                   f"{min_dn:g} DN above black. Error bars: the 1-sigma noise expected in the patch mean "
                   "from the photon transfer model (shot and read noise). Points inside their error bars "
                   f"agree with a linear sensor; the gray band is the +/-{100 * tol:g}% verdict threshold. "
                   "A trend with exposure would point to an exposure-time or processing error; because the "
                   "bracket was shot in reverse exposure order, slow light drift would look the same.")
    paths = [out_dir / f"{prefix}linearity_loglog.png", out_dir / f"{prefix}linearity_error.png"]
    for fig, path in zip((fig1, fig2), paths):
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.savefig(path, dpi=130)
        if show:
            plt.show()
        plt.close(fig)
    return paths


def plot_alignment(pairs, shifts, frames, ref, path, step_sd=0.05, show=False):
    """Three panels for the bracket alignment, with a caption.

    (a) Each frame's shift relative to the reference frame (dx, dy), with a band of
        +/- step_sd sqrt(steps from the reference): the chain's expected error, from the
        simulated per-pair error of cross_correlation_shift.
    (b) Per neighbor pair, the smoothed RMS difference of the pair's common-range images before
        and after undoing the measured shift (burst.alignment_residuals): lower after = the shift
        explains real misregistration.
    (c) Per neighbor pair, the rotation from the four quadrants, degrees.

    Returns
    -------
    path
    """
    t = frames["exposure_s"].to_numpy()
    x = np.arange(len(t))
    labels = [shutter_label(v) for v in t]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    band = step_sd * np.sqrt(np.abs(x - ref))
    ax[0].fill_between(x, -band, band, color="0.88", label=f"±{step_sd:g} px × √steps (expected error)")
    ax[0].plot(x, shifts[:, 0], "o-", color=psu.PSU_BLUE, label="dx (right +)")
    ax[0].plot(x, shifts[:, 1], "s-", color=psu.PSU_WARM, label="dy (down +)")
    ax[0].axvline(ref, color="k", lw=0.8, ls=":")
    ax[0].set(title=f"(a) shift of each frame vs. the reference ({labels[ref]})", ylabel="px (plane pixels = 2 sensor px)")
    xp = np.arange(len(pairs)) + 0.5
    pl = [f"{shutter_label(a)}→{shutter_label(b)}" for a, b in zip(pairs["t_a"], pairs["t_b"])]
    ax[1].plot(xp, pairs["rms_before"], "o-", color="0.5", label="before")
    ax[1].plot(xp, pairs["rms_after"], "o-", color=psu.PSU_BLUE, label="after undoing the shift")
    ax[1].set(title="(b) misregistration of each neighbor pair", ylabel="RMS difference (log light, smoothed)")
    ax[2].bar(xp, pairs["rot_deg"], color=psu.PSU_BLUE, width=0.6)
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set(title="(c) rotation of each pair (clockwise +)", ylabel="degrees")
    for a in ax:
        a.title.set_fontsize(10)
    ax[0].set_xticks(x, labels, rotation=60, fontsize=7)
    for a in ax[1:]:
        a.set_xticks(xp, pl, rotation=60, fontsize=6, ha="right")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    _caption(fig, "Each frame is aligned to its one-stop neighbor on images clamped to the light range both "
                  "frames show validly (common_range_pair), by plain cross-correlation; the pair shifts are "
                  "summed outward from the reference, the frame with the most pixels neither clipped nor dim. "
                  "(a) The band is the measurement's expected error: shifts outside it are real motion of the "
                  "camera between frames; inside it, they cannot be told from zero. (b) Each pair's "
                  "residual before and after: after should be lower wherever a real shift was measured; a pair "
                  "that stays high holds motion a shift cannot undo (rotation, or something moving). "
                  "(c) Quadrant shifts give the rotation; a tripod should read near 0 (the estimate is low by "
                  "up to about 25% on simulated data).")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_radiance(merged, rgb, frames, path, factor=4, show=False):
    """Four panels for the radiance map (Prof. James McNames' notebook A, part 3, extended),
    with a caption.

    (a) Ê (mean green) on a log scale, 0.1 to 99.9 percentile. (b) the longest exposure used at
    each block (weight > 0): the frame holding the most electrons there. (c) a quick color look:
    the linear sRGB radiance with its luminance mapped to a log scale and its chromaticity kept,
    NOT the tone map (critical path 8). (d) predicted noise of the merge, sd / Ê in percent, log
    color scale.

    Parameters
    ----------
    merged : dict from hdr.merge_radiance.  rgb : (2h, 2w, 3) linear sRGB from hdr.radiance_rgb.
    factor : shrink factor for display (plane pixels per figure pixel).

    Returns
    -------
    path
    """
    t = frames["exposure_s"].to_numpy()
    g = (merged["E"][1] + merged["E"][2]) / 2
    g_small = block_reduce(np.clip(g, 1e-9, None), factor)
    lo, hi = np.percentile(g_small[np.isfinite(g_small)], [0.1, 99.9])
    logE = np.clip((np.log2(np.clip(g_small, lo, None)) - np.log2(lo)) / np.log2(hi / lo), 0, 1)
    longest = merged["longest"][::factor, ::factor][:g_small.shape[0], :g_small.shape[1]]
    rgb_s = np.stack([block_reduce(rgb[..., c], 2 * factor) for c in range(3)], axis=-1)
    Y = np.clip(rgb_s @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-9, None)
    ylo, yhi = np.percentile(Y, [0.5, 99.9])
    Yd = np.clip((np.log2(np.clip(Y, ylo, None)) - np.log2(ylo)) / np.log2(yhi / ylo), 0, 1)
    look = np.clip(rgb_s / Y[..., None] * Yd[..., None], 0, 1) ** (1 / GAMMA)
    rel = 100 * np.sqrt(block_reduce(np.nan_to_num(merged["var"][1], nan=0), factor)) / np.clip(g_small, 1e-9, None)

    fig, ax = plt.subplots(2, 2, figsize=(13, 10.5))
    ax[0, 0].imshow(logE, cmap="gray", interpolation="none")
    ax[0, 0].set_title(f"(a) Ê (green) on a log scale: {np.log2(hi / lo):.1f} stops, 0.1-99.9 percentile",
                       fontsize=10)
    cmap = plt.get_cmap("viridis", len(t) + 1)
    im = ax[0, 1].imshow(longest, cmap=cmap, vmin=-1.5, vmax=len(t) - 0.5, interpolation="none")
    cb = fig.colorbar(im, ax=ax[0, 1], ticks=range(-1, len(t)), fraction=0.035)
    cb.ax.set_yticklabels(["none"] + [shutter_label(x) for x in t], fontsize=7)
    ax[0, 1].set_title("(b) longest exposure used (not clipped)", fontsize=10)
    ax[1, 0].imshow(look, interpolation="none")
    ax[1, 0].set_title("(c) quick look: log luminance, colors kept (not the tone map)", fontsize=10)
    im = ax[1, 1].imshow(np.clip(rel, 0.1, 100), cmap="magma_r", interpolation="none",
                         norm=plt.matplotlib.colors.LogNorm(vmin=0.1, vmax=100))
    fig.colorbar(im, ax=ax[1, 1], fraction=0.035).set_label("% (sd / Ê)", fontsize=8)
    ax[1, 1].set_title("(d) predicted noise of the merge, per plane pixel", fontsize=10)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    _caption(fig, "The radiance map Ê: light per second at every pixel, from every exposure that did not clip "
                  "there, weighted by the inverse of its predicted noise (merge_radiance). (a) Its range on a log "
                  "scale. (b) Which exposure each area mainly comes from: short exposures for the bulbs, long ones "
                  "for the room. (c) Color check only: luminance squeezed onto a log scale so every area shows, "
                  "hue and saturation kept; tone mapping is a later step. (d) The noise the photon transfer model "
                  "predicts for the merge, sd / Ê per plane pixel: lowest where several exposures overlap "
                  "with plenty of light, highest in the darkest corners.")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_sample_preview(crops, black, white_level, shutter, path):
    """Each committed sample crop, from one frame, in rough color: exactly what the .npy files hold.

    For checking the content before committing. Saved under output/ (ignored by git).

    Parameters
    ----------
    crops : dict name -> (4, h, w) DN, one frame of each crop.  shutter : label of that frame.

    Returns
    -------
    path
    """
    fig, axes = plt.subplots(1, len(crops), figsize=(6 * len(crops), 5.5), squeeze=False)
    for ax, (name, f) in zip(axes[0], crops.items()):
        rgb, _ = rough_rgb(f, black, white_level)
        ax.imshow(rgb, interpolation="none")
        ax.set_title(f"{name}: {f.shape[1]} x {f.shape[2]} plane px, {shutter}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Everything the committed sample holds (one frame shown; every frame is in the files)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_noise_dr(times, K, c_dn2, span_dn, dr, cmp_, path, cmp_flat=None, show=False):
    """Two panels, with a caption: SNR vs. radiance for each frame and the merge; measured vs. predicted noise.

    (a) SNR against radiance (electrons per second per pixel), log-log: one thin curve per frame
        (each ends where it clips) and the inverse-variance merge (hdr.merged_snr), with SNR 1 and
        10 marked and the merged floors.
    (b) Per brightness band: the merge's noise measured against the reference (with its 95% CI),
        the noise model's prediction, and the reference's own residual noise. cmp_flat: the same
        measurement on flat blocks only (check 7e), drawn as green diamonds beside each band.

    Returns
    -------
    path
    """
    t = np.asarray(times, float)
    e_max = span_dn / t.min()
    E = np.geomspace(e_max * 1e-10, e_max, 800)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    for tj in t:
        Ej = E[E * tj <= span_dn]
        ax[0].loglog(Ej / K, Ej * tj / np.sqrt(K * Ej * tj + c_dn2), color="0.75", lw=0.8)
    ax[0].loglog(E / K, hdr.merged_snr(E, t, K, c_dn2, span_dn), color=psu.PSU_BLUE, lw=2, label="merged bracket")
    ax[0].plot([], [], color="0.75", lw=0.8, label="each frame alone")
    for snr, ls in ((1, ":"), (10, "--")):
        ax[0].axhline(snr, color="k", lw=0.8, ls=ls)
        row = dr[dr["snr"] == snr].iloc[0]
        ax[0].axvline(row["e_floor"] / K, color=psu.PSU_WARM, lw=0.8, ls=ls,
                      label=f"merged floor, SNR {snr}: {row['merged']:.1f} stops")
    ax[0].set(xlabel="radiance (electrons per second per pixel)", ylabel="SNR", ylim=(0.1, None),
              title="(a) what the bracket can record")
    ax[0].legend(fontsize=7, loc="upper left")
    if cmp_ is not None and len(cmp_):
        x = np.arange(len(cmp_))
        ax[1].errorbar(x, cmp_["measured_pct"], yerr=[cmp_["measured_pct"] - cmp_["measured_lo"],
                       cmp_["measured_hi"] - cmp_["measured_pct"]], fmt="o", color=psu.PSU_BLUE, capsize=3,
                       label="merge, measured vs. reference")
        ax[1].plot(x, cmp_["predicted_pct"], "s", color=psu.PSU_WARM, label="merge, noise model")
        ax[1].plot(x, cmp_["reference_pct"], "^", color="0.5", label="reference's own noise")
        if cmp_flat is not None and len(cmp_flat):
            xf = np.array([list(cmp_["band"]).index(b) for b in cmp_flat["band"]]) + 0.15
            ax[1].errorbar(xf, cmp_flat["measured_pct"], yerr=[cmp_flat["measured_pct"] - cmp_flat["measured_lo"],
                           cmp_flat["measured_hi"] - cmp_flat["measured_pct"]], fmt="D", color=psu.PSU_GREEN,
                           capsize=3, label="merge, measured, flat blocks only")
        ax[1].set_xticks(x, cmp_["band"], fontsize=8)
        ax[1].set_yscale("log")
        ax[1].legend(fontsize=7)
    ax[1].set(ylabel="noise, sd / signal (%)", title="(b) the merge's noise, measured and predicted")
    for a in ax:
        a.title.set_fontsize(10)
    _caption(fig, "(a) SNR per pixel against the light reaching it, from the photon transfer model (ISO 200). Each "
                  "thin curve is one exposure, cut off where it clips; the blue curve is the inverse-variance merge "
                  "of all of them, whose floor sits far below any single frame's and whose ceiling is the shortest "
                  "frame's. (b) Per band of brightness, the merge's actual noise (its difference from a many-frame "
                  "tripod average, with the average's own noise and any brightness bias removed) next to what the "
                  "noise model predicts; above the prediction means errors the model does not hold. Green "
                  "diamonds: flat blocks only, where a 0.2 px misregistration cannot add much error (check 7e).")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_reference_registration(img_a, img_b, reg, path, show=False):
    """Three panels to judge the reference's registration by eye: merge frame, shifted reference, difference.

    img_a, img_b are common_range_pair's log images (merge frame, reference); img_b is moved by
    (reg["dx"], reg["dy"]) with burst.undo_shift. If the registration is right the difference is
    flat grey noise; edges that show twice, or the whole scene, mean the images do not line up.
    """
    b = bu.undo_shift(img_b, reg["dx"], reg["dy"])
    d = b - img_a
    lim = float(np.nanpercentile(np.abs(d), 99)) or 1.0
    lo, hi = np.percentile(img_a, [0.5, 99.5])
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    ax[0].imshow(img_a, cmap="gray", vmin=lo, vmax=hi)
    ax[1].imshow(b, cmap="gray", vmin=lo, vmax=hi)
    ax[2].imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim)
    titles = ["(a) merge's frame", f"(b) reference moved by ({reg['dx']:+.2f}, {reg['dy']:+.2f}) px",
              "(c) (b) - (a), log light"]
    for a, ttl in zip(ax, titles):
        a.set_title(ttl, fontsize=10)
        a.set_axis_off()
    verdict = "passes" if reg["ok"] else "FAILS"
    _caption(fig, f"Registration of the tripod reference to the merge {verdict} its checks: estimators agree "
                  f"within {max(abs(reg['pc_dx'] - reg['dx']), abs(reg['pc_dy'] - reg['dy'])):.2f} px, quadrants "
                  f"within {reg['quad_spread_px']:.2f} px, smoothed RMS {reg['rms_before']:.4f} before and "
                  f"{reg['rms_after']:.4f} after. Both images are clamped to their common light range and logged. "
                  "Lined up, (c) is flat noise; edges drawn twice or a whole second scene mean they are not.")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_tonemap(panels, curves, Y, path, width=900, caption=None, show=False):
    """Display images side by side, then the display curves against scene luminance.

    Layout after Prof. James McNames' notebook A, part 4: two linear scalings and sE / (1 + sE)
    side by side, then the curves on a log axis.

    panels : {title: display-linear rgb (h, w, 3), 0..1}; each is shrunk to `width` px by area
    averaging and shown through the sRGB curve (psu.linear_to_srgb).
    curves : {label: callable Y -> display-linear luminance}, drawn over the 0.01-99.99 percentile
    range of Y (positive values), sRGB-encoded, with the 1st and 99th percentiles marked.
    caption : replaces the default caption (the whole-image one).
    """
    n = len(panels)
    fig = plt.figure(figsize=(4.2 * n + 4.2, 4.6))
    gs = fig.add_gridspec(1, n + 1)
    colors = [psu.PSU_BLUE, psu.PSU_WARM, psu.PSU_GREEN, "0.4"]
    for k, (title, img) in enumerate(panels.items()):
        h, w = img.shape[:2]
        small = img if w <= width else cv2.resize(img, (width, max(1, round(h * width / w))),
                                                  interpolation=cv2.INTER_AREA)
        ax = fig.add_subplot(gs[k])
        ax.imshow(np.clip(psu.linear_to_srgb(np.clip(small, 0, 1)), 0, 1))
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    ax = fig.add_subplot(gs[n])
    pos = Y[Y > 0]
    lo, p1, p99, hi = np.percentile(pos, [0.01, 1, 99, 99.99])
    v = np.logspace(np.log10(lo), np.log10(hi), 400)
    for (label, f), col in zip(curves.items(), colors):
        ax.semilogx(v, psu.linear_to_srgb(np.clip(f(v), 0, 1)), color=col, lw=2, label=label)
    for x in (p1, p99):
        ax.axvline(x, color="0.6", ls=":", lw=1)
    ax.set(xlabel="scene luminance Y (DN per second, log)", ylabel="display value (sRGB)", ylim=(0, 1.02))
    ax.set_title("(d) the curves; dotted: 1st and 99th percentile", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _caption(fig, caption or "One curve for every pixel. Linear and set for the lights, the room is black; set for the room, "
                  "the lights and everything near them are white. Reinhard's sY / (1 + sY), with s putting the "
                  "scene's log-average at 0.18, shows both, but its slope falls as 1 / (1 + sY), so the brightest "
                  "areas keep little contrast. Colors are scaled by luminance, so hues are kept unless a channel "
                  "passes 1 (a bright colored bulb).")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_fusion(res, labels, zoom, path, width=900, show=False):
    """Prof. James McNames' notebook A, part 6, in color: which exposure weighs most, then three
    blends; whole image and a zoom.

    Row 1, whole image (shrunk to `width` px): (a) index of the largest weight per pixel, colored
    from the shortest exposure (dark) to the longest (bright); (b) pixel by pixel; (c) weights
    smoothed; (d) band by band (the fusion). Row 2: the same at full resolution inside `zoom`
    ((row, col, h, w) in image pixels).
    """
    r0, c0, hh, ww = zoom
    win = np.s_[r0:r0 + hh, c0:c0 + ww]
    n = len(labels)
    cmap = plt.get_cmap("viridis", n)
    fig, ax = plt.subplots(2, 4, figsize=(17, 9.4))
    for row, view in enumerate((None, win)):
        for col, key in enumerate(("winner", "naive", "smoothed", "fused")):
            img = res[key] if view is None else res[key][view]
            if view is None and img.shape[1] > width:
                hgt = max(1, round(img.shape[0] * width / img.shape[1]))
                img = cv2.resize(img.astype(np.float32), (width, hgt),
                                 interpolation=cv2.INTER_NEAREST if key == "winner" else cv2.INTER_AREA)
            a = ax[row, col]
            if key == "winner":
                im = a.imshow(img, cmap=cmap, vmin=-0.5, vmax=n - 0.5, interpolation="nearest")
            else:
                a.imshow(np.clip(img, 0, 1))
            a.set_axis_off()
            if view is None:
                a.set_title(["(a) largest weight", "(b) pixel by pixel", "(c) weights smoothed",
                             "(d) band by band (fused)"][col], fontsize=10)
        if row == 0:
            ax[0, 0].add_patch(Rectangle((c0 * width / res["fused"].shape[1], r0 * width / res["fused"].shape[1]),
                                         ww * width / res["fused"].shape[1], hh * width / res["fused"].shape[1],
                                         fill=False, edgecolor="yellow", lw=1.2))
    cax = fig.add_axes([0.035, 0.3, 0.008, 0.5])
    cb = fig.colorbar(im, cax=cax, ticks=range(0, n, max(1, n // 8)))
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.set_yticklabels([labels[k] for k in range(0, n, max(1, n // 8))], fontsize=7)
    _caption(fig, "Exposure fusion (Mertens et al.): each pixel comes mostly from the exposures that show it "
                  "with contrast, saturated color and a mid-gray level. (a) The exposure with the largest weight; "
                  "the yellow box is the zoom (bottom row, full resolution). (b) Weights applied pixel by pixel "
                  "leave seams where the winner changes; (c) smoothing the weights blurs the seams into halos; (d) "
                  "blending band by band in a Laplacian pyramid, each band with weights as smooth as itself, "
                  "avoids both. No radiance map and no tone curve: the result is a display image directly.")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.96, bottom=0.1, wspace=0.03, hspace=0.06)
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_side_by_side(images, path, caption, show=False):
    """Display images (0..1, already gamma-encoded) next to each other at full resolution, titled, captioned."""
    n = len(images)
    h, w = next(iter(images.values())).shape[:2]
    fig, ax = plt.subplots(1, n, figsize=(min(5.0, 12.0 / n) * n, min(5.0, 12.0 / n) * h / w + 1.4))
    for a, (title, img) in zip(np.atleast_1d(ax), images.items()):
        a.imshow(np.clip(img, 0, 1), interpolation="none")
        a.set_title(title, fontsize=10)
        a.set_axis_off()
    _caption(fig, caption)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_fusion_crops(res, labels, crops, path, show=False):
    """plot_fusion for crops only (no whole image), for a public README: one row per crop.

    Layout after Prof. James McNames' notebook A, part 6, as plot_fusion.

    Columns: (a) the exposure with the largest weight, (b) pixel by pixel, (c) weights smoothed,
    (d) band by band (the fusion). crops : {name: (row, col, h, w)} in image pixels; crops that do
    not fit the image are left out (none left: nothing is drawn, returns None). Each row's
    height follows its crop's aspect ratio.
    """
    H, W = res["fused"].shape[:2]
    crops = {k: v for k, v in crops.items() if v[0] + v[2] <= H and v[1] + v[3] <= W}
    if not crops:
        return None
    n = len(labels)
    cmap = plt.get_cmap("viridis", n)
    col_w = 3.6
    heights = [col_w * hh / ww for (_, _, hh, ww) in crops.values()]
    fig = plt.figure(figsize=(4 * col_w + 1.0, sum(heights) + 0.5 * len(crops) + 1.3))
    gs = fig.add_gridspec(len(crops), 4, height_ratios=heights, left=0.07, right=0.995, top=0.97,
                          bottom=1.3 / (sum(heights) + 0.5 * len(crops) + 1.3), wspace=0.03, hspace=0.12)
    titles = ["(a) largest weight", "(b) pixel by pixel", "(c) weights smoothed", "(d) band by band (fused)"]
    im = None
    for row, (name, (r0, c0, hh, ww)) in enumerate(crops.items()):
        win = np.s_[r0:r0 + hh, c0:c0 + ww]
        for col, key in enumerate(("winner", "naive", "smoothed", "fused")):
            a = fig.add_subplot(gs[row, col])
            if key == "winner":
                im = a.imshow(res[key][win], cmap=cmap, vmin=-0.5, vmax=n - 0.5, interpolation="nearest")
            else:
                a.imshow(np.clip(res[key][win], 0, 1), interpolation="antialiased")
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if row == 0:
                a.set_title(titles[col], fontsize=10)
            if col == 0:
                a.set_ylabel(name.replace("_", " "), fontsize=10)
    if im is not None:
        cax = fig.add_axes([0.012, 0.35, 0.008, 0.45])
        ticks = list(range(0, n, max(1, n // 8)))
        cb = fig.colorbar(im, cax=cax, ticks=ticks)
        cb.ax.yaxis.set_ticks_position("right")
        cb.ax.set_yticklabels([labels[k] for k in ticks], fontsize=7)
    _caption(fig, f"Exposure fusion (Mertens et al.) of a {n}-frame bracket, no radiance map and no tone curve. "
                  "(a) Which exposure each pixel takes most from: short ones in the lights, long ones in the "
                  "shadows. (b) Blending with those weights pixel by pixel leaves seams where the choice changes; "
                  "(c) smoothing the weights blurs the seams into halos; (d) blending band by band in a Laplacian "
                  "pyramid, each band with weights as smooth as itself, avoids both.")
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_methods_grid(images, regions, path, caption, max_px=900, show=False):
    """Display images side by side (columns) for each region (rows), each panel titled.

    After Prof. James McNames' notebook A, part 7 (each output whole and on chosen crops).

    images : {title: (H, W, 3) gamma-encoded display image, 0..1}, all the same size.
    regions : {row label: (row, col, h, w)} in image pixels; a region wider than max_px is shrunk
    by area averaging for the figure (use the full image as one region for an overview). Regions
    that do not fit are left out; with none left nothing is drawn and None is returned.
    """
    H, W = next(iter(images.values())).shape[:2]
    regions = {k: v for k, v in regions.items() if v[0] + v[2] <= H and v[1] + v[3] <= W}
    if not regions:
        return None
    ncol, col_w = len(images), 4.2
    heights = [col_w * hh / ww for (_, _, hh, ww) in regions.values()]
    total = sum(heights) + 0.5 * len(regions) + 1.3
    fig = plt.figure(figsize=(ncol * col_w + 0.6, total))
    gs = fig.add_gridspec(len(regions), ncol, height_ratios=heights, left=0.04, right=0.995, top=0.97,
                          bottom=1.3 / total, wspace=0.03, hspace=0.12)
    for row, (label, (r0, c0, hh, ww)) in enumerate(regions.items()):
        for col, (title, img) in enumerate(images.items()):
            panel = img[r0:r0 + hh, c0:c0 + ww]
            if ww > max_px:
                panel = cv2.resize(panel, (max_px, max(1, round(hh * max_px / ww))), interpolation=cv2.INTER_AREA)
            a = fig.add_subplot(gs[row, col])
            a.imshow(np.clip(panel, 0, 1), interpolation="antialiased")
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if row == 0:
                a.set_title(title, fontsize=10)
            if col == 0:
                a.set_ylabel(label, fontsize=10)
    _caption(fig, caption)
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


def colormap_rgb(x, name="viridis"):
    """Values 0..1 as an RGB float32 image through a Matplotlib colormap (a panel for plot_methods_grid)."""
    return plt.get_cmap(name)(np.asarray(x, np.float32))[..., :3].astype(np.float32)
