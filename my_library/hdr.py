"""Bracketed-exposure HDR: loading a bracket, finding where it clips, and summarizing each frame.

A bracket is N raw frames of one static scene at one ISO, with the shutter time varied. Raw values
are proportional to light (verified for this camera in Part 0, linearity_test.py), so after the
black level is removed, frame j at pixel i holds z_ij ≈ E_i Δt_j, with E_i the light reaching the
pixel. A frame is useful at a pixel only where it is neither clipped (z at the sensor ceiling) nor
dim (z buried in read noise); the merge (later items) combines the frames that are.

Symbols follow Prof. James McNames' Lecture 14 slides and 14_computational_photography_a.ipynb:
E is light in electrons per second, Δt_j the exposure time, z_ij the raw value.

Attribution: adapted from Professor James McNames' 14_computational_photography_a.ipynb (EE 513,
Portland State University, Fall 2026), extended here to the four Bayer planes, color and
per-frame reporting; each function's docstring says what it takes:
    setup cell (read_dng, load_bracket, clip_level): load_bracket, electrons_per_pixel,
        conversion_gain, read_noise_e, clip_level, bracket_shifts (chaining to a reference);
    part 1 (pyramids): gaussian_pyramid, laplacian_pyramid, collapse;
    part 2 (marked): clipped_mask, clip_threshold, dim_mask, bracket_summary;
    part 3 (merge, merged noise): merge_radiance, merge_taper, merged_snr;
    part 4 (Reinhard, linear panels): log_average, reinhard_global, linear_display;
    parts 5-6 (fusion): mertens_weight, exposure_fusion, frame_display, local_tonemap_fusion,
        virtual_exposure;
    parts 6-7 (choosing a window): window_scores, pick_window.
psu_imaging (his course library) supplies the sRGB curve. Methods from the literature are cited
where used: Debevec and Malik 1997 (radiance map), Reinhard et al. 2002 (global tone map), Burt
and Adelson 1983 (Laplacian pyramid), Mertens et al. 2007 (exposure fusion), Janesick 2007
(photon transfer). Written with help from Claude Opus 5.5 (Anthropic).
"""
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.registration import phase_cross_correlation

import my_library.burst as bu
import my_library.isp as isp
import my_library.noise_measurement as nm
import my_library.image_metadata as meta
import my_library.sample_data as sd
import psu_imaging as psu   # Prof. James McNames: sRGB transfer curve

CLIP_MIN_FRACTION = 1e-3   # notebook A: a plateau holding under 0.1% of the pixels is not clipping
CLIP_FRACTION = 0.99       # at or above 0.99 of the span (black to clip level) counts as clipped
CLIP_PREDICT_MIN = 0.25    # ladder_clipped_masks: predict only from pixels at >= 0.25 of the span
CLIP_PREDICT_SIGMA = 3.0   # ladder_clipped_masks: predict from the value minus 3 noise sd
CLIP_LADDER_GROW = 2       # px: clipping carried from other frames grown by this (frames shift, Q6)
DIM_ELECTRONS = 10.0       # notebook A: under 10 e- per pixel the SNR is under about 2 (shot + read)
                           # (noise-equivalent e-, see electrons_per_pixel: per-pixel SNR is exact)
FOCUS_RATIO_TOL = 1.25     # a sharpness ratio outside [1/1.25, 1.25] flags a pair (focus_ratios)
FOCUS_MIN_SNR = 0.5        # sharper frame below this edge-to-noise energy: ratio reported as low SNR


def load_bracket(paths):
    """Read a bracket of raw files as Bayer planes in DN, sorted from shortest to longest exposure.

    Adapted from Prof. James McNames' load_bracket and read_dng (notebook A): read every frame and
    sort by exposure time. Kept here as the four Bayer planes in DN, not summed 2 x 2 blocks.

    Exposure time and ISO come from each file's EXIF (meta.raw_metadata); the planes from
    bu.load_rggb_planes_dn (cropped to RGGB, nothing subtracted). Raises ValueError if the
    frames do not share one ISO, one CFA pattern and one plane shape, since a bracket that
    varies the ISO adds no dynamic range (the assignment, Track A) and the merge needs one
    noise model.

    Parameters
    ----------
    paths : list of str or Path, raw files.

    Returns
    -------
    planes : uint16 array (N, 4, h, w), RGGB order (bu.RGGB_PLANES), sorted by exposure time.
    frames : DataFrame, one row per frame in the same order: file, exposure_s, iso, white_level.
    """
    rows, stack, patterns = [], [], set()
    for p in paths:
        m = meta.raw_metadata(p)
        planes, pattern = bu.load_rggb_planes_dn(p)
        rows.append(dict(file=Path(p).name, exposure_s=float(m["exposure_s"]), iso=m["iso"],
                         white_level=m["white_level"]))
        stack.append(planes)
        patterns.add(pattern)
    frames = pd.DataFrame(rows)
    if frames["iso"].nunique() != 1:
        raise ValueError(f"bracket mixes ISOs {sorted(frames['iso'].unique())}: vary the shutter only")
    if len(patterns) != 1 or len({s.shape for s in stack}) != 1:
        raise ValueError("bracket mixes CFA patterns or frame sizes")
    order = np.argsort(frames["exposure_s"].to_numpy(), kind="stable")
    return np.stack([stack[i] for i in order]), frames.iloc[order].reset_index(drop=True)


def clip_level(values, min_fraction=CLIP_MIN_FRACTION):
    """The raw value where a sensor clips, found as the plateau that clipped pixels pile up on.

    Adapted from Prof. McNames' clip_level (notebook A): among the brightest 10% of `values`,
    take the most common value. If it holds at least `min_fraction` of all the pixels, that
    value is the clip level; otherwise nothing clipped and NaN is returned. This finds the
    real ceiling rather than assuming one. On the ISO 200 bracket it found 4095 DN in red and
    blue, the declared white level. Part 0's 4077 DN was a clipped-patch mean, not a ceiling.

    One condition added to the notebook's rule: the plateau must also lie in the top
    `min_fraction` of the frame, i.e. at or above its (1 - min_fraction) quantile. Without it, a
    frame that never clipped can report a false level: dim raw values are integers that repeat,
    so the most common bright value easily passes the 0.1% count (a test on psu's sensor model
    found 503 DN on an unclipped 1/64 s frame). Clipped pixels are the brightest in the frame,
    so a real plateau always passes. The quantile, not the maximum, is used so a few pixels
    sharpened above the plateau (these files are sharpened, Part 0) do not hide it.

    Parameters
    ----------
    values : array of raw DN (any shape), one plane of one frame.
    min_fraction : float, smallest share of all pixels that counts as a plateau.

    Returns
    -------
    float, the clip level in DN, or NaN if the frame did not clip.
    """
    v = np.asarray(values).ravel()
    bright = v[v >= np.percentile(v, 90)]
    vals, counts = np.unique(bright, return_counts=True)
    k = np.argmax(counts)
    at_top = vals[k] >= np.quantile(v, 1 - min_fraction)
    return float(vals[k]) if counts[k] >= min_fraction * v.size and at_top else np.nan


def bracket_clip_levels(planes, white_level):
    """Clip level per frame and per Bayer plane, and one level per plane for the whole bracket.

    The ceiling is a property of the sensor and the raw writer, so it should agree from frame
    to frame; the per-frame table shows whether it does. The bracket's level for a plane is the
    median over the frames where that plane clipped, or `white_level` if it never clipped.

    Parameters
    ----------
    planes : (N, 4, h, w) raw DN.
    white_level : float, the declared white level (fallback).

    Returns
    -------
    per_frame : (N, 4) float array, NaN where a frame's plane did not clip.
    levels : (4,) float array, DN.
    """
    per_frame = np.array([[clip_level(p) for p in frame] for frame in planes])
    # Median per plane over the frames that clipped; a plane that never clipped (green, on the ISO
    # 200 bracket) falls back to the white level. Done column by column, because np.nanmedian
    # warns on an all-NaN column.
    levels = [np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else float(white_level)
              for col in per_frame.T]
    return per_frame, np.array(levels, dtype=float)


def clip_threshold(levels, black, fraction=CLIP_FRACTION):
    """The DN at or above which a pixel counts as clipped, per plane: black + fraction (level - black).

    One fraction of the span, used everywhere a pixel is judged clipped (masks, the ceiling
    table, the linearity patches), so every step agrees on which pixels are clipped. 0.99 is
    linearity_test.py's rule (Part 0, failure mode 1). A fixed 8 DN margin (notebook A) was used
    before; it fits a sensor that clips on one value, but green here spreads over the top few DN
    without a plateau and Part 0's clipped green patch averaged about 4077 DN, 18 DN below the
    4095 ceiling (tracker Q17). At ISO 200 (span about 3568 DN) 0.99 puts the threshold about
    36 DN below the clip level. Cost: a pixel at 99-99.9% of the span is dropped from that frame,
    which the next shorter frame of the bracket covers.

    Parameters
    ----------
    levels : (4,) clip level per plane, DN.  black : (4,) black level per plane, DN.
    fraction : float, share of the span.

    Returns
    -------
    float array (4,), DN.
    """
    b = np.asarray(black, float)
    return b + fraction * (np.asarray(levels, float) - b)


def clipped_mask(frame_planes, levels, black, fraction=CLIP_FRACTION):
    """Pixels (2 x 2 Bayer blocks) where any of the four planes is at or above its clip threshold.

    One clipped plane is enough: its color is wrong there, so the merge must not use that frame
    at that block (notebook A marks a block by the largest of its four values). The threshold is
    clip_threshold: `fraction` of the way from black to the clip level.

    Parameters
    ----------
    frame_planes : (4, h, w) raw DN.  levels : (4,) clip level per plane, DN.
    black : (4,) black level per plane, DN.  fraction : float, share of the span.

    Returns
    -------
    bool array (h, w).
    """
    th = clip_threshold(levels, black, fraction).reshape(4, 1, 1)
    return np.any(np.asarray(frame_planes, float) >= th, axis=0)


def ladder_clipped_masks(planes, frames, levels, black, K, read_e, fraction=CLIP_FRACTION,
                         min_level=CLIP_PREDICT_MIN, n_sigma=CLIP_PREDICT_SIGMA, grow=CLIP_LADDER_GROW):
    """Clipped blocks per frame using the whole bracket, not one frame at a time (tracker Q17, Q22).

    Why. On these files a saturated green pixel can read BELOW the clip threshold in long frames:
    a bulb that reaches 4095 DN at 1/2000 s reads about 4018 DN at 1 s (DECISIONS.md, Part 1),
    under the 4059 DN threshold, so clipped_mask alone passes it as valid. No fixed threshold is
    safe against that, but the bracket itself is: in a static scene a pixel's value above black
    grows as E Δt, so
      1. carried:   a pixel clipped in frame j is clipped in every longer frame k;
      2. predicted: a pixel at x_j of the span in frame j reaches x_j Δt_k / Δt_j in frame k.
         It is marked clipped if the lower bound (x_j - n_sigma sd_j) Δt_k / Δt_j >= fraction,
         sd_j from the per-pixel noise model, sqrt(K DN + (K read_e)^2 + 1/12) / span.
    Prediction uses only pixels at >= min_level of the span. Extrapolating from dim pixels
    multiplies any fixed offset (warm pixels, black error) by up to Δt_k / Δt_j (10^4 across
    this bracket) and would mark them clipped; above 0.25 of the span such offsets are tiny and
    the extrapolation is at most about 4x. Both rules only ever add clipping, so errors go the
    safe way for the merge: a near-saturated valid pixel may be dropped from one frame (the
    shorter frames still cover it), a saturated one is not kept.

    Residual, measured on a simulated bracket with the same pull-down (tests/test_hdr.py): every
    block 5% or more past saturation is caught; 91% of those 2-5% past and 65% of those 0-2% past
    (the 3-sd lower bound is too cautious there). A missed block reads about 2% low. In
    return, 0.4% of blocks at 90-97% of saturation are dropped. A merge weight that tapers to 0
    near the top of the range reduces what slips through further.

    Per Bayer plane, then any plane marks the 2 x 2 block (as clipped_mask). Carried and predicted
    blocks that the frame itself does not show as clipped are grown by `grow` px, because the
    frames are matched pixel for pixel and tripod frames shift slightly (Q6); after alignment,
    set grow from the measured residual shifts. A hot pixel clipped in every frame is direct in
    every frame and is not grown.

    Parameters
    ----------
    planes : (N, 4, h, w) DN, sorted by exposure (load_bracket).  frames : DataFrame (exposure_s).
    levels, black : (4,) DN.  K : DN per electron (per pixel).  read_e : electrons.
    fraction : clip threshold as a share of the span (clip_threshold).
    min_level, n_sigma : prediction limits, see above.  grow : px.

    Returns
    -------
    bool array (N, h, w): direct clipping (clipped_mask) plus carried and predicted clipping.
    """
    t = frames["exposure_s"].to_numpy(float)
    b = np.asarray(black, np.float32).reshape(4, 1, 1)
    span = np.asarray(levels, np.float32).reshape(4, 1, 1) - b
    rate = np.zeros(planes.shape[1:], np.float32)      # lower bound on light, share of span per s
    core = np.zeros(planes.shape[2:], bool)            # undilated clipping carried up the ladder
    kernel = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
    out = []
    for f, tk in zip(planes, t):
        direct = clipped_mask(f, levels, black, fraction)
        core = core | direct | np.any(rate * tk >= fraction, axis=0)
        added = core & ~direct
        if grow > 0 and added.any():
            added = cv2.dilate(added.astype(np.uint8), kernel).astype(bool)
        out.append(direct | added)
        dn = np.asarray(f, np.float32) - b
        x = dn / span
        sd = np.sqrt(K * np.clip(dn, 0, None) + (K * read_e) ** 2 + 1 / 12) / span
        rate = np.maximum(rate, np.where(x >= min_level, (x - n_sigma * sd) / tk, 0.0))
    return np.stack(out)


def electrons_per_pixel(frame_planes, black, K):
    """Mean signal per pixel of each 2 x 2 block, in electrons: mean_c (DN_c - black_c) / K.

    As Prof. James McNames' read_dng (notebook A), which gives each 2 x 2 block's black-subtracted
    sum divided by K; here the mean of the four, per pixel.

    With K from a per-pixel photon transfer curve on these files (K_PTC), these are
    noise-equivalent electrons: the Poisson count with the same per-pixel SNR as the file. The
    files' noise is filtered (neighbor correlation about -0.08), so K_PTC = K_true / S with S
    the share of variance that survives averaging (noise_measurement.correlation_sum). Per-pixel
    SNR, merge weights and the dim threshold are right on K_PTC; physical counts (full well,
    photons) need K_true = K_PTC S.

    Parameters
    ----------
    frame_planes : (4, h, w) raw DN.  black : (4,) black level per plane, DN.
    K : float, conversion gain in DN per electron (photon transfer curve at this ISO).

    Returns
    -------
    float32 array (h, w).
    """
    b = np.asarray(black, float).reshape(4, 1, 1)
    return ((np.asarray(frame_planes, np.float32) - b).mean(axis=0) / K).astype(np.float32)


def dim_mask(frame_planes, black, K, clipped, threshold_e=DIM_ELECTRONS):
    """Unclipped blocks with under `threshold_e` electrons per pixel (Prof. James McNames' notebook A,
    part 2: marked's blue pixels, under 10 electrons).

    At 10 e- with about 2.9 e- read noise (ISO 200, Project 2 PTC), SNR = 10 / sqrt(10 + 2.9^2)
    ≈ 2.3, so these blocks add little to the merge.

    Returns
    -------
    bool array (h, w).
    """
    return (electrons_per_pixel(frame_planes, black, K) < threshold_e) & ~clipped


def conversion_gain(cal, iso, path, black, white):
    """Conversion gain K (DN per electron) for an ISO, and where it came from.

    Measured first, by the photon transfer method (Janesick 2007): the row for exactly this ISO in
    calibration/noise_model.csv
    (Project 2: ISO 200, K = 0.790 DN/e-). No nearest-ISO substitute, because K scales with
    analog gain. Otherwise the file's own DNG NoiseProfile, read as in Prof. McNames' read_dng
    (notebook A): K = S (white - black), the camera's model rather than a measurement.

    Parameters
    ----------
    cal : dict from calibration.load_calibration.  iso : int.  path : one raw file of the bracket.
    black : float, mean black level, DN.  white : float, white level, DN.

    Returns
    -------
    (K, K_sd, source) : float, float (NaN if unknown), str.
    """
    noise = cal.get("noise")
    if noise is not None and (noise["iso"] == iso).any():
        r = noise[noise["iso"] == iso].iloc[0]
        return float(r["K_dn_per_e"]), float(r["K_sd"]), f"photon transfer at ISO {iso}, calibration/"
    profile = meta.noise_profile(path)
    if profile is None:
        raise ValueError(f"no photon transfer at ISO {iso} and no NoiseProfile in {Path(path).name}")
    return float(profile[0][0]) * (white - black), np.nan, f"DNG NoiseProfile (vendor model), ISO {iso}"


def read_noise_e(cal, iso, path, K, black, white):
    """Read noise in electrons RMS at an ISO: measured if possible, else the DNG NoiseProfile.

    Measured: read_e from the photon transfer row for exactly this ISO (Project 2: 2.87 e- at
    ISO 200). Otherwise the NoiseProfile's O term (variance at zero signal, as a fraction of the
    span squared): sigma_DN = sqrt(O) (white - black), divided by K, as in Prof. James McNames'
    read_dng (notebook A). Read noise from the photon transfer curve: Janesick 2007.

    Returns
    -------
    float, electrons.
    """
    noise = cal.get("noise")
    if noise is not None and (noise["iso"] == iso).any():
        return float(noise[noise["iso"] == iso].iloc[0]["read_e"])
    profile = meta.noise_profile(path)
    if profile is None:
        raise ValueError(f"no photon transfer at ISO {iso} and no NoiseProfile in {Path(path).name}")
    return float(np.sqrt(profile[0][1]) * (white - black) / K)


def bracket_summary(planes, frames, levels, black, K, clipped=None):
    """One row per frame: exposure, stops below the longest, fractions clipped and dim, median signal.

    Adapted from Prof. James McNames' notebook A, part 2 (percent clipped and dim per exposure,
    and the stops the bracket spans).

    Parameters
    ----------
    planes : (N, 4, h, w) raw DN, sorted by exposure.  frames : DataFrame from load_bracket.
    levels : (4,) clip level per plane, DN.  black : (4,) DN.  K : DN per electron.
    clipped : optional (N, h, w) bool masks (ladder_clipped_masks); default clipped_mask per frame.

    Returns
    -------
    DataFrame with columns file, exposure_s, stops (log2 of Δt over the longest Δt, so 0 for the
    longest and negative below it), iso, clipped_pct (from `clipped`), clipped_direct_pct
    (clipped_mask alone), dim_pct, median_e (electrons per pixel).
    """
    rows = []
    t_max = frames["exposure_s"].max()
    for k, (f, (_, meta_row)) in enumerate(zip(planes, frames.iterrows())):
        direct = clipped_mask(f, levels, black)
        clip = direct if clipped is None else clipped[k]
        e = electrons_per_pixel(f, black, K)
        dim = (e < DIM_ELECTRONS) & ~clip
        rows.append(dict(file=meta_row["file"], exposure_s=meta_row["exposure_s"],
                         stops=float(np.log2(meta_row["exposure_s"] / t_max)), iso=meta_row["iso"],
                         clipped_pct=100.0 * clip.mean(), clipped_direct_pct=100.0 * direct.mean(),
                         dim_pct=100.0 * dim.mean(),
                         median_e=float(np.median(e))))
    return pd.DataFrame(rows)


def sensor_to_plane(rect):
    """Slices into a Bayer plane for a rectangle given in full-frame sensor pixels.

    Crops in the tracker and the To Do are measured on the full landscape image (row, col,
    height, width). Each Bayer plane has one pixel per 2 x 2 block, so every number halves.

    Parameters
    ----------
    rect : (row, col, height, width) in sensor pixels.

    Returns
    -------
    (slice, slice) into a plane.
    """
    r, c, h, w = (int(v) // 2 for v in rect)
    return np.s_[r:r + h], np.s_[c:c + w]


def probe_slices(sensor_row, sensor_col, half=8):
    """Plane slices of the +/- `half` plane-pixel window around a point given in sensor pixels."""
    r, c = sensor_row // 2, sensor_col // 2
    return np.s_[max(r - half, 0):r + half + 1], np.s_[max(c - half, 0):c + half + 1]


def ceiling_table(planes, frames, white_level, black, fraction=CLIP_FRACTION, probes=()):
    """Largest value per frame and Bayer plane, and how many pixels count as clipped against white.

    The plateau rule in clip_level needs 0.1% of a plane (about 3000 pixels) on one value, so a
    single small light that clips is invisible to it. This table shows such lights directly
    (tracker Q17). `probes` adds the largest green value (G1 or G2) within +/- 8 plane pixels
    of named points, e.g. one bulb.

    Parameters
    ----------
    planes : (N, 4, h, w) DN.  frames : DataFrame from load_bracket.  white_level : DN.
    black : (4,) DN.  fraction : share of the span (clip_threshold).
    probes : sequence of (name, sensor_row, sensor_col).

    Returns
    -------
    DataFrame: exposure_s, max_R, max_G1, max_G2, max_B, near_R, near_G1, near_G2, near_B, and
    per probe: <name> (largest green), <name>_R and <name>_B (largest red and blue).
    """
    names = list(bu.RGGB_PLANES)
    th = clip_threshold(np.full(4, float(white_level)), black, fraction)
    rows = []
    for f, t in zip(planes, frames["exposure_s"]):
        row = dict(exposure_s=float(t))
        for c, plane, th_c in zip(names, f, th):
            row[f"max_{c}"] = int(plane.max())
            row[f"near_{c}"] = int((plane >= th_c).sum())
        for name, sr, sc in probes:
            win = f[(slice(None),) + probe_slices(sr, sc)]
            row[name] = int(win[1:3].max())
            row[f"{name}_R"], row[f"{name}_B"] = int(win[0].max()), int(win[3].max())
        rows.append(row)
    return pd.DataFrame(rows)


def bracket_patch_levels(planes, frames, patches, black, levels):
    """Mean signal of each green plane in each patch, per frame, as linearity_test.py expects.

    Builds the same table as linearity_test.collect_levels, but from a bracket already in memory,
    so linearity_test.build_curves / analyze_curves / frame_ratios / plot_results apply unchanged.
    Signal = (DN - black) / (clip level - black), not clipped below 0. Capture order is the
    file-name order (Part 0: file-name order = capture order).

    Parameters
    ----------
    planes : (N, 4, h, w) DN.  frames : DataFrame from load_bracket.
    patches : sequence of (name, (row, col, height, width)) in sensor pixels.
    black, levels : (4,) black and clip level per plane, DN.

    Returns
    -------
    DataFrame with file, exposure_s, iso, green (0 = G1, 1 = G2), patch (index into patches),
    patch_name, level, clip_frac (share at or above CLIP_FRACTION), black_dn, saturation_dn, order.
    """
    rows = []
    for f, (_, m) in zip(planes, frames.iterrows()):
        for green, plane_index in ((0, 1), (1, 2)):
            span = levels[plane_index] - black[plane_index]
            for k, (name, rect) in enumerate(patches):
                patch = (f[plane_index][sensor_to_plane(rect)].astype(np.float64) - black[plane_index]) / span
                rows.append(dict(file=m["file"], exposure_s=m["exposure_s"], iso=m["iso"], green=green,
                                 patch=k, patch_name=name, level=float(patch.mean()),
                                 clip_frac=float((patch >= CLIP_FRACTION).mean()),
                                 black_dn=float(black[plane_index]), saturation_dn=float(levels[plane_index])))
    df = pd.DataFrame(rows)
    rank = {name: i for i, name in enumerate(sorted(df["file"].unique()))}
    df["order"] = df["file"].map(rank)
    return df


def green_rate(frame_planes, black, t):
    """Mean of the two green planes above black, divided by exposure time: light in DN per second."""
    g = (frame_planes[1].astype(np.float64) - black[1] + frame_planes[2] - black[2]) / 2
    return g / t


def gradient_energy(rate, variance, level, weight, mask, rho=0.0):
    """Weighted mean squared neighbor contrast of an image, and the part noise alone explains.

    For horizontal and vertical neighbor pairs (i, j) both inside `mask`, with difference
    d = x_i - x_j, the image's own smoothed level m = (level_i + level_j) / 2, the noise variance
    of the difference V = (var_i + var_j)(1 - rho) and a weight w = (weight_i + weight_j) / 2:
        G = sum w (d / m)^2 / sum w        N = sum w V / m^2 / sum w
    E[d^2] = (true d)^2 + V, so G - N estimates the scene's edge contrast: blur lowers it, and
    noise does not raise it.

    To compare two frames, give each its OWN smoothed `level` (so blur that moves light from a
    bright core into its surroundings is not mistaken for contrast) and the SAME `weight` (so both
    are averaged over the same pixels in the same proportions). The weight used by focus_ratios
    is the pair's mean smoothed level, which under shot noise is the pair's signal-to-noise
    squared, up to a constant. Four variants failed on synthetic scenes, which is why it is
    built this way:
    - Absolute differences let bright smooth lights dominate and hid a blurred texture.
    - Unweighted contrast let noisy dim pixels bias ratios 10-20% low.
    - Weights from each frame's own noisy values read the noisier frame up to 25% low.
    - One shared level for both frames inverted the ratio next to bright lights.
    rho is the neighbor noise correlation (Part 0: about -0.08 on these files).

    Parameters
    ----------
    rate : 2-D image.  variance : 2-D noise variance per pixel of `rate`.
    level : 2-D smoothed `rate` (positive inside `mask`).  weight : 2-D, non-negative.
    mask : 2-D bool, pixels allowed.  rho : float, neighbor noise correlation.

    Returns
    -------
    (G, N, n_pairs) : float, float, int.
    """
    num, noise, total, n = 0.0, 0.0, 0.0, 0
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        ok = mask[a] & mask[b]
        m2 = ((level[a][ok] + level[b][ok]) / 2) ** 2
        w = (weight[a][ok] + weight[b][ok]) / 2
        num += float((w * (rate[a][ok] - rate[b][ok]) ** 2 / m2).sum())
        noise += float((w * (variance[a][ok] + variance[b][ok]) * (1 - rho) / m2).sum())
        total += float(w.sum())
        n += int(ok.sum())
    return (num / total, noise / total, n) if n and total > 0 else (np.nan, np.nan, 0)


def focus_ratios(planes, frames, black, levels, K, read_e, rect, min_e=DIM_ELECTRONS, rho=0.0, rho_g=0.0,
                 min_pairs=500):
    """Sharpness of each frame relative to the next longer one, over one fixed window.

    For each adjacent pair (k, k+1) the window's pixels that are at least 2 px from any clipped
    pixel and hold at least `min_e` electrons in BOTH frames are compared in light per second (DN / Δt), so the same
    scene structure is measured in both, with the same weights (gradient_energy). min_e is the "dim" threshold, not higher: a higher one
    keeps only the bright side of each edge, and the edges themselves drop out of the mask (a
    blurred frame then passed unnoticed in a synthetic test at 100 e-). The noise term below
    makes dim pixels safe to keep. Each frame's noise variance per pixel comes from the
    photon transfer model plus quantization, var(DN) = K * signal_DN + (K * read_e)^2 + 1/12,
    times (1 + rho_g) / 2 for the mean of the two green planes (rho_g: their noise correlation in
    one Bayer block; 0 halves it) and divided by Δt^2. ratio = (G_k - N_k) / (G_k+1 - N_k+1) from
    gradient_energy (noise-weighted contrast): about 1 if both frames are equally sharp; well below 1 if frame k is
    blurred (a focus change), well above 1 if frame k+1 is. A frame that alone lost focus shows
    from both sides: ratio >> 1 for the pair before it and << 1 for the pair after it.
    On the course sensor model, equally sharp frames read 0.96-1.00 once both frames' edge
    energy is at least twice their noise, and drift low (to about 0.83) as that falls toward 0.3.
    A frame blurred by sigma = 2 px read about 3 before it and 0.25 after it.
    flag: "low SNR" if neither frame's edge energy reaches FOCUS_MIN_SNR times its noise (the
    ratio then wanders by about 10% on the course sensor model); "check" if the ratio is outside
    [1/FOCUS_RATIO_TOL, FOCUS_RATIO_TOL]; "ok" otherwise. The gate uses the sharper frame of the
    pair only: blur lowers the blurred frame's own edge energy, so gating on the weaker frame would
    file the very failure being looked for as "low SNR" (found in a test). If the blurred frame's
    edge energy falls to or below its noise, its edge term is taken as 0, so the ratio is 0 (or
    inf), flagged "check".

    Parameters
    ----------
    planes : (N, 4, h, w) DN, sorted by exposure.  frames : DataFrame from load_bracket.
    black, levels : (4,) DN.  K : DN per electron.  read_e : read noise, electrons.
    rect : (row, col, height, width) in sensor pixels.  min_e : electrons per pixel.
    rho : neighbor noise correlation.  rho_g : G1-G2 noise correlation (neighbor_correlation_test).
    min_pairs : fewer usable neighbor pairs gives NaN.

    Returns
    -------
    DataFrame, one row per pair: file_a, t_a, file_b, t_b, n_pairs, snr_a, snr_b (scene gradient
    energy over noise energy in each frame), ratio (NaN if too few pairs or if neither frame's
    edges reach FOCUS_MIN_SNR; 0 or inf if one frame's edges sink into its noise), flag.
    """
    sl = sensor_to_plane(rect)
    t = frames["exposure_s"].to_numpy()
    rows = []
    for k in range(len(planes) - 1):
        f_a, f_b = (planes[j][(slice(None),) + sl] for j in (k, k + 1))
        rate_a, rate_b = green_rate(f_a, black, t[k]), green_rate(f_b, black, t[k + 1])
        # Each frame's own level, smoothed 5 x 5 so it carries little of the frame's noise; one
        # shared weight (the mean level) so both frames are averaged over the same pixels.
        lev_a, lev_b = cv2.blur(rate_a, (5, 5)), cv2.blur(rate_b, (5, 5))
        weight = (lev_a + lev_b) / 2
        # Stay 2 px clear of clipping: the 5 x 5 level would average in capped values there.
        clipped = (clipped_mask(f_a, levels, black) | clipped_mask(f_b, levels, black)).astype(np.uint8)
        near_clip = cv2.dilate(clipped, np.ones((5, 5), np.uint8)).astype(bool)
        both = (~near_clip & (electrons_per_pixel(f_a, black, K) >= min_e)
                & (electrons_per_pixel(f_b, black, K) >= min_e) & (lev_a > 0) & (lev_b > 0))
        (ga, na, n), (gb, nb, _) = (
            gradient_energy(rate, (K * np.clip(lev, 0, None) * tj + (K * read_e) ** 2 + 1 / 12) * (1 + rho_g) / 2 / tj ** 2,
                            lev, weight, both, rho)
            for rate, lev, tj in ((rate_a, lev_a, t[k]), (rate_b, lev_b, t[k + 1])))
        edge_a, edge_b = ga - na, gb - nb      # edge energy above noise; <= 0 means no edges left
        snr_a, snr_b = (edge_a / na, edge_b / nb) if n else (np.nan, np.nan)
        # Gate on the SHARPER frame only. A frame blurred until its edges sink into its noise
        # (edge <= 0) is the failure being looked for, so its ratio is 0 (or inf) and flagged.
        if n < min_pairs or not max(snr_a, snr_b) >= FOCUS_MIN_SNR:
            ratio, flag = np.nan, "low SNR"
        else:
            ratio = max(edge_a, 0.0) / edge_b if edge_b > 0 else np.inf
            flag = "ok" if 1 / FOCUS_RATIO_TOL <= ratio <= FOCUS_RATIO_TOL else "check"
        rows.append(dict(file_a=frames["file"].iloc[k], t_a=t[k], file_b=frames["file"].iloc[k + 1],
                         t_b=t[k + 1], n_pairs=n, snr_a=snr_a, snr_b=snr_b, ratio=ratio, flag=flag))
    return pd.DataFrame(rows)


def common_range_pair(f_a, f_b, t_a, t_b, black, levels, K, min_e=DIM_ELECTRONS, fraction=CLIP_FRACTION):
    """Two frames of a bracket as images of the same scene, for measuring the shift between them.

    Each frame is turned into light per second (mean green above black, / Δt), 3 x 3 median
    filtered (isolated hot pixels out), and clamped to the range both frames show validly:
        lo = min_e electrons in the SHORTER frame, as light per second  (below: noise)
        hi = the clip threshold of the LONGER frame, as light per second (above: clipped)
    then log. Inside [lo, hi] both frames measure the same light; outside, both are flat at the
    same value. So clipped and dark areas look alike in both and move with the scene. Masking
    them out instead (zeros) would leave the mask edges fixed in both images and pull the
    measured shift toward zero.

    Parameters
    ----------
    f_a, f_b : (4, h, w) DN.
    t_a, t_b : exposure times, s.
    black, levels : (4,) DN.
    K : DN per electron.
    min_e : electrons.
    fraction : clip threshold share of the span.

    Returns
    -------
    (img_a, img_b, (lo, hi)) : float32 log images, and the range in DN per second.
    """
    t_short, t_long = min(t_a, t_b), max(t_a, t_b)
    thr = clip_threshold(levels, black, fraction)
    lo = min_e * K / t_short
    hi = (min(thr[1], thr[2]) - (black[1] + black[2]) / 2) / t_long
    out = []
    for f, t in ((f_a, t_a), (f_b, t_b)):
        r = cv2.medianBlur(green_rate(f, black, t).astype(np.float32), 3)
        out.append(np.log(np.clip(r, lo, hi)).astype(np.float32))
    return out[0], out[1], (lo, hi)


def cross_correlation_shift(img_a, img_b, upsample=100):
    """Sub-pixel translation of img_b relative to img_a by plain (unwhitened) cross-correlation.

    The peak of the cross-correlation (img_a ⋆ img_b) sits at the shift. Each image has its mean
    removed and a Hann window applied (no false edge from the FFT's wrap-around), and the peak is
    refined to 1/upsample px by scikit-image's matrix-multiply DFT (phase_cross_correlation with
    normalization=None). Phase correlation (burst.estimate_shift, Project 2) divides the
    cross-power spectrum by its magnitude, which gives every frequency equal weight, noise
    included. On simulated brackets (5 scenes, 13 one-stop pairs each, known sub-pixel shifts)
    plain cross-correlation erred 0.044-0.057 px RMS per pair, phase correlation 0.072-0.115 px, so
    this is the main estimator and phase correlation the cross-check.

    Returns
    -------
    (dx, dy) : how far img_b's content sits right (+dx) and down (+dy) of img_a's, in pixels
    (the same convention as burst.estimate_shift; undo with burst.undo_shift).
    """
    win = np.outer(np.hanning(img_a.shape[0]), np.hanning(img_a.shape[1])).astype(np.float32)
    a = (img_a - img_a.mean()) * win
    b = (img_b - img_b.mean()) * win
    with warnings.catch_warnings():
        # skimage's optional RMS-error estimate (discarded here) is undefined for mean-removed
        # images and warns; the shift is unaffected.
        warnings.filterwarnings("ignore", message="Could not determine RMS error")
        sk, _, _ = phase_cross_correlation(a, b, upsample_factor=upsample, normalization=None)
    return float(-sk[1]), float(-sk[0])                 # skimage: (row, col) that moves b onto a


def rotation_from_quadrants(img_a, img_b):
    """Rotation of img_b relative to img_a (degrees), from the translation of each quadrant.

    A small rotation by theta about the centre moves a point at (x, y) by (-theta y, theta x), so
    the four quadrants shift differently: theta ≈ (dy_right - dy_left) / (x_right - x_left) and
    theta ≈ -(dx_bottom - dx_top) / (y_bottom - y_top), averaged. Quadrant centres are W/2 and
    H/2 apart. Each quadrant shift is cross_correlation_shift.

    Sign: positive = clockwise as displayed (image rows run down). On a simulated bracket a
    0.3 degree rotation of one frame read 0.22-0.29 degrees (it underestimates by up to about 25%),
    with opposite signs in the pair into and the pair out of that frame; other pairs read under
    0.07 degrees.

    Returns
    -------
    (theta_deg, spread_px) : rotation, and the largest quadrant-to-quadrant shift difference.
    """
    h, w = img_a.shape
    q = {}
    for name, (rs, cs) in {"tl": (slice(0, h // 2), slice(0, w // 2)), "tr": (slice(0, h // 2), slice(w // 2, w)),
                           "bl": (slice(h // 2, h), slice(0, w // 2)), "br": (slice(h // 2, h), slice(w // 2, w))}.items():
        q[name] = np.array(cross_correlation_shift(img_a[rs, cs], img_b[rs, cs]))
    theta_y = ((q["tr"][1] + q["br"][1]) - (q["tl"][1] + q["bl"][1])) / 2 / (w / 2)
    theta_x = -((q["bl"][0] + q["br"][0]) - (q["tl"][0] + q["tr"][0])) / 2 / (h / 2)
    shifts = np.array(list(q.values()))
    return float(np.degrees((theta_x + theta_y) / 2)), float(np.ptp(shifts, axis=0).max())


def register_reference(img_a, img_b, max_disagree=0.5, max_spread=1.0):
    """Shift of a reference image (img_b) onto a merge frame (img_a), and whether to trust it.

    The shift is cross_correlation_shift. Three checks, each able to catch a false peak:
        agree   : |phase correlation (burst.estimate_shift) - cross-correlation| <= max_disagree px
                  on both axes; two estimators that weight frequencies differently rarely share
                  a false peak.
        rigid   : the four quadrants' shifts differ by <= max_spread px (rotation_from_quadrants);
                  a reframed, rotated or zoomed scene does not move as one piece.
        improves: the smoothed RMS difference after undoing the shift is no larger than before
                  (burst.alignment_residuals); a wrong shift makes the pair match worse.
    ok = all three. For the bracket's one-stop pairs (check 5a) the estimators agreed within
    0.19 px and the quadrants within a fraction of a pixel.

    Parameters
    ----------
    img_a, img_b : (h, w) float images of the same scene (common_range_pair output).
    max_disagree, max_spread : pixels.

    Returns
    -------
    dict: dx, dy, pc_dx, pc_dy, rot_deg, quad_spread_px, rms_before, rms_after, agree, rigid,
    improves, ok.
    """
    dx, dy = cross_correlation_shift(img_a, img_b)
    pc_dx, pc_dy, _ = bu.estimate_shift(img_a, img_b)
    rot, spread = rotation_from_quadrants(img_a, img_b)
    pair = np.stack([img_a, img_b])
    before = float(bu.alignment_residuals(pair, np.zeros((2, 2)))[1])
    after = float(bu.alignment_residuals(pair, np.array([[0.0, 0.0], [dx, dy]]))[1])
    r = dict(dx=dx, dy=dy, pc_dx=float(pc_dx), pc_dy=float(pc_dy), rot_deg=rot, quad_spread_px=spread,
             rms_before=before, rms_after=after,
             agree=bool(max(abs(pc_dx - dx), abs(pc_dy - dy)) <= max_disagree),
             rigid=bool(spread <= max_spread), improves=bool(after <= before))
    r["ok"] = r["agree"] and r["rigid"] and r["improves"]
    return r


def bracket_shifts(planes, frames, black, levels, K, ref_index):
    """Translation of every frame of a bracket relative to a reference frame, by chaining neighbors.

    Frames many stops apart share almost no validly exposed pixels, so each frame k+1 is measured
    against its neighbor k (one stop apart here) on common_range_pair images, with
    cross_correlation_shift. The pair shifts are summed outward from
    `ref_index`, so each frame's shift is the sum of the steps between it and the reference;
    independent per-step errors grow like sqrt(number of steps). The chaining follows Prof. James
    McNames' load_bracket (notebook A), which chains each frame's warp onto its neighbor's toward
    the reference; here the steps are translations by cross-correlation, not SIFT homographies.

    Checks per pair: Project 2's burst.estimate_shift (Hann-windowed phase correlation, a
    different estimator and implementation; method per Prof. McNames' HW7), rotation from the
    four quadrants (rotation_from_quadrants),
    and the RMS difference of the pair's images before and after undoing the shift
    (burst.alignment_residuals: smoothed, so it scores the outcome, not the noise).

    Parameters
    ----------
    planes : (N, 4, h, w) DN, sorted by exposure.  frames : DataFrame (file, exposure_s).
    black, levels : (4,) DN.  K : DN per electron.  ref_index : frame the others are aligned to.

    Returns
    -------
    pairs : DataFrame, one row per neighbor pair: file_a, t_a, file_b, t_b, dx, dy (b relative to
        a, px), pc_ddx, pc_ddy (phase correlation minus dx, dy), rot_deg, quad_spread_px,
        rms_before, rms_after.
    shifts : (N, 2) array of (dx, dy) of each frame relative to the reference; row ref = (0, 0).
        Undo with burst.undo_shift(plane, dx, dy) on every plane of the frame.
    """
    t = frames["exposure_s"].to_numpy()
    rows, steps = [], []
    for k in range(len(planes) - 1):
        a, b, _ = common_range_pair(planes[k], planes[k + 1], t[k], t[k + 1], black, levels, K)
        dx, dy = cross_correlation_shift(a, b)
        pc_dx, pc_dy, _ = bu.estimate_shift(a, b)
        rot, spread = rotation_from_quadrants(a, b)
        pair = np.stack([a, b])
        before = bu.alignment_residuals(pair, np.zeros((2, 2)))[1]
        after = bu.alignment_residuals(pair, np.array([[0.0, 0.0], [dx, dy]]))[1]
        rows.append(dict(file_a=frames["file"].iloc[k], t_a=t[k], file_b=frames["file"].iloc[k + 1], t_b=t[k + 1],
                         dx=dx, dy=dy, pc_ddx=pc_dx - dx, pc_ddy=pc_dy - dy, rot_deg=rot,
                         quad_spread_px=spread, rms_before=before, rms_after=after))
        steps.append((dx, dy))
    steps = np.array(steps).reshape(-1, 2)
    cum = np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])     # frame k relative to frame 0
    return pd.DataFrame(rows), cum - cum[ref_index]


def alignment_reference(clipped):
    """The frame the others are aligned to: the one that carries the merge, so it is not resampled.

    Why. Aligning resamples every frame but the reference (bilinear, align_planes), and a
    fractional shift averages neighbors: per-pixel noise variance falls by
    resample_variance_factor (0.25-1, 0.30 at (0.44, 0.29) px) while resolution falls with it.
    In the inverse-variance merge a frame's weight grows with its exposure (Δt^2 / var, about Δt
    under shot noise), so on each block the longest unclipped frame carries the most weight
    (with one-stop spacing, at least half). Resampling that frame would make the merge blurrier
    and credit it with a noise reduction that is interpolation, not merging (the reshoot: the
    1 s frame, 68% of the light, was resampled at variance factor 0.30). So the reference is the
    frame that is the longest unclipped exposure on the most blocks.

    The shifts are measured between neighbors and chained either way (bracket_shifts); the
    reference only sets which frame stays at zero. The farthest frame is up to N - 1 steps away,
    chained error about step_sd sqrt(N - 1) (0.19 px for 15 frames at 0.05 px per step).

    Parameters
    ----------
    clipped : (N, h, w) bool, sorted by exposure (ladder_clipped_masks).

    Returns
    -------
    int
    """
    c = np.asarray(clipped, bool)
    ok = ~c
    longest = len(c) - 1 - np.argmax(ok[::-1], axis=0)        # last unclipped frame per block
    counts = np.bincount(longest[ok.any(axis=0)].ravel(), minlength=len(c))
    return int(np.argmax(counts))


MERGE_TAPER_FROM = 0.90   # merge weight 1 up to 0.9 of the span, falling to 0 at the clip threshold
MERGE_TAPER_SMOOTH = 1.5  # px: the taper is judged on the frame smoothed by this (merge_taper)


def align_planes(planes, shifts):
    """Undo each frame's shift on all four Bayer planes (burst.undo_shift, bilinear), as uint16.

    A frame whose shift is (0, 0) (the reference) is copied untouched. Bilinear resampling is a
    convex combination (no overshoot past black or the clip level, unlike cubic), rounded back
    to integer DN (rounding adds 1/12 DN^2, negligible next to the noise). It low-passes each
    shifted frame a little (burst.undo_shift's note); for the merge that only lowers noise.

    Parameters
    ----------
    planes : (N, 4, h, w) uint16 DN.  shifts : (N, 2) (dx, dy) from bracket_shifts.

    Returns
    -------
    uint16 (N, 4, h, w).
    """
    out = np.empty_like(planes)
    for k, (f, (dx, dy)) in enumerate(zip(planes, shifts)):
        out[k] = f if dx == 0 and dy == 0 else np.stack([bu.undo_shift(p, dx, dy) for p in f])
    return out


def resample_variance_factor(shifts, rho=0.0):
    """How much bilinear resampling (align_planes) scales each frame's per-pixel noise variance.

    Undoing a shift with fractional parts (fx, fy) makes each output pixel the weighted mean of
    four inputs, weights (1-fx, fx) x (1-fy, fy), so independent noise variance is scaled by
    ((1-fx)^2 + fx^2)((1-fy)^2 + fy^2): 1 for a whole-pixel shift, 0.25 at half a pixel on both
    axes, 4/9 on average (burst.undo_shift's note). Neighboring pixels become correlated, so this
    is the per-pixel variance only, which is what the merge's weights and its per-pixel noise
    use. Without it, on a simulated bracket with sub-pixel shifts, frames read RMS chi 0.53-0.87
    instead of about 1 (frame_consistency).

    Correlated input noise. These files' noise is not independent: neighbors in a Bayer plane
    correlate at rho of about -0.08 (Part 0, sharpening in the DNG). Two neighbors weighted
    (1-f, f) then add 2 rho f (1-f) var to each axis's factor,
        ((1-fx)^2 + fx^2 + 2 rho fx (1-fx)) ((1-fy)^2 + fy^2 + 2 rho fy (1-fy)),
    taking the diagonal neighbor's correlation as the product of the two axes' (a separable
    filter). At half a pixel on both axes and rho = -0.08 this is 0.21 instead of 0.25: white
    noise's formula overstates the variance by up to 8% per axis. rho = 0 gives the formula above.

    Parameters
    ----------
    shifts : (N, 2) (dx, dy).  rho : lag-1 noise correlation within a plane (NEIGHBOR_RHO).

    Returns
    -------
    (N,) float.
    """
    f = np.abs(np.asarray(shifts, float)) % 1.0
    return np.prod((1 - f) ** 2 + f ** 2 + 2 * rho * f * (1 - f), axis=1)


def aligned_clipped_masks(aligned, frames, levels, black, K, read_e, shifts, grow=1):
    """Ladder clip masks rebuilt on aligned frames, grown 1 px on every frame that was resampled.

    ladder_clipped_masks assumes the frames match pixel for pixel, so after alignment it is run
    again on the aligned planes, with its carried/predicted growth set to `grow` (the chain's
    residual error is about 0.1-0.2 px). Resampling also mixes a clipped pixel into its
    neighbors: a bilinear blend of a clipped 4095 DN and an unclipped neighbor reads below the
    threshold but is wrong (the clipped value was only a lower bound). So the whole mask of a
    shifted frame is dilated by `grow` px; the reference frame (not resampled) is left as is.

    Returns
    -------
    bool (N, h, w).
    """
    masks = ladder_clipped_masks(aligned, frames, levels, black, K, read_e, grow=grow)
    kernel = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
    for k, (dx, dy) in enumerate(shifts):
        if dx != 0 or dy != 0:
            masks[k] = cv2.dilate(masks[k].astype(np.uint8), kernel).astype(bool)
    return masks


def merge_taper(frame_planes, black, levels, clipped, taper_from=MERGE_TAPER_FROM, fraction=CLIP_FRACTION,
                smooth_sigma=0.0):
    """Per-block weight of one frame in the merge: 1 below `taper_from` of the span, 0 at clipping.

    x = the largest of the block's four planes as a share of its span. The weight is 1 for
    x <= taper_from, falls linearly to 0 at x = fraction (the clip threshold), and is 0 where
    `clipped` is set. Notebook A uses 1 or 0; the taper keeps the top of the range, where these
    files misbehave (green reads up to 2% low near saturation, tracker Q22), from counting fully.

    smooth_sigma > 0 (the merge uses MERGE_TAPER_SMOOTH): x is taken on each plane smoothed by a
    Gaussian of that many px. A weight that falls as the block's OWN value rises gives less
    weight where noise pushed the value up, so the merge reads low inside the taper (simulated,
    flat field at 0.945 of the span: -0.02%, small but 6 standard errors). Smoothed, the block's
    own noise is a few percent of what sets its weight, and the bias is gone within 3 standard
    errors. Clipping (`clipped`) is still judged per block.

    Returns
    -------
    float32 (h, w) in [0, 1].
    """
    b = np.asarray(black, np.float32).reshape(4, 1, 1)
    span = (np.asarray(levels, np.float32).reshape(4, 1, 1) - b)
    xs = (np.asarray(frame_planes, np.float32) - b) / span
    if smooth_sigma > 0:
        xs = np.stack([cv2.GaussianBlur(p, (0, 0), smooth_sigma) for p in xs])
    x = xs.max(axis=0)
    w = np.clip((fraction - x) / (fraction - taper_from), 0, 1)
    return np.where(clipped, 0, w).astype(np.float32)


RATIO_MIN_FRACTION = 0.05  # exposure_ratios: shorter frame's green at >= 5% of the span (black errors negligible)
RATIO_MIN_BLOCKS = 200     # exposure_ratios: fewer usable blocks, the pair keeps its EXIF ratio


def exposure_ratios(aligned, frames, black, levels, clipped, min_fraction=RATIO_MIN_FRACTION,
                    taper_from=MERGE_TAPER_FROM, min_blocks=RATIO_MIN_BLOCKS, tile=32, n_boot=500, seed=0,
                    select_sigma=1.5):
    """Measured exposure ratio of every neighbor pair of an aligned bracket, against EXIF's.

    Why. The merge divides each frame by its Δt, so a frame whose real integration differs from
    EXIF's ExposureTime reads high or low by that factor everywhere it counts. On the reshoot the
    1/10000 s to 1/2000 s frames read 0.5-1.3 noise sd above the merge on average (frame_consistency)
    and the brightest band, which they carry, read +2.8% against the reference; Part 0 had already
    seen responsivity swing 0.88-1.14 at 2-4 ms. Estimating the exposure ratios from the images
    themselves is the standard remedy (Mitsunaga and Nayar 1999 estimate them jointly with the
    response; here the response is linear, Part 1b, so only the ratios are needed).

    Math. In a static, aligned scene each frame's green above black is z_k = E Δt_k^eff, so for
    neighbors k, k + 1 the ratio Δt_{k+1}^eff / Δt_k^eff = E[z_{k+1}] / E[z_k] on any block both
    record linearly. It is estimated as a ratio of sums over the usable blocks, sum z_{k+1} /
    sum z_k: unbiased to first order in the noise, unlike a mean or median of per-block ratios
    (the ratio of two noisy numbers is biased upward). Usable: neither frame clipped (ladder
    masks) nor in its taper (block max <= taper_from of the span, where the green pull-down
    starts), and the shorter frame's green >= min_fraction of the span (a 0.1 DN black error is
    then under 0.06%). Those levels are judged on each frame smoothed by a Gaussian of `select_sigma`
    px, not on the block's own value: choosing blocks by their own noisy value drops the noise
    at the edges in one direction and biases the ratio low (simulated: +0.06% to +0.25% on the
    shortest frame's time, its CI missing the truth). Blocks whose log ratio sits more than 4 robust sd (1.4826 MAD) from the
    median are dropped first (residual misalignment at edges, motion). 95% CI by resampling
    tile x tile blocks (neighbors are not independent). Drift in the light between two frames
    is included, which is wanted: the merge needs each frame's light x time, whatever its cause.

    Parameters
    ----------
    aligned : (N, 4, h, w) DN, aligned, sorted by exposure.  frames : DataFrame (file, exposure_s).
    black, levels : (4,) DN.  clipped : (N, h, w) bool (aligned_clipped_masks).
    min_fraction, taper_from : shares of the span.  min_blocks : fewer, the pair is not measured.
    tile, n_boot, seed : bootstrap.  select_sigma : px, smoothing of the levels blocks are chosen by.

    Returns
    -------
    DataFrame, one row per pair: file_a, file_b, t_a, t_b, exif_ratio (t_b / t_a), ratio, ratio_lo,
    ratio_hi (NaN if not measured), n_blocks, dev_pct (100 (ratio / exif_ratio - 1)), measured.
    """
    t = frames["exposure_s"].to_numpy(float)
    bg = (float(black[1]) + float(black[2])) / 2
    span_g = float(np.mean(np.asarray(levels, float)[1:3] - np.asarray(black, float)[1:3]))
    rng = np.random.default_rng(seed)
    h, w = aligned.shape[2:]
    tiles = (np.arange(h)[:, None] // tile) * ((w + tile - 1) // tile) + np.arange(w)[None, :] // tile
    green = lambda f: (f[1].astype(np.float32) + f[2].astype(np.float32)) / 2 - bg
    bl = np.asarray(black, np.float32).reshape(4, 1, 1)
    span4 = np.asarray(levels, np.float32).reshape(4, 1, 1) - bl
    smooth = lambda img: cv2.GaussianBlur(img, (0, 0), select_sigma)

    def top_ok(f, c):
        """Not clipped and every plane, smoothed, under the taper: judged off the block's own noise."""
        x = (f.astype(np.float32) - bl) / span4
        return ~c & (np.max([smooth(p) for p in x], axis=0) <= taper_from)

    full = [top_ok(f, c) for f, c in zip(aligned, clipped)]
    rows = []
    for k in range(len(t) - 1):
        a, b = green(aligned[k]), green(aligned[k + 1])
        use = full[k] & full[k + 1] & (smooth(a) >= min_fraction * span_g) & (a > 0) & (b > 0)
        row = dict(file_a=frames["file"].iloc[k], file_b=frames["file"].iloc[k + 1], t_a=t[k], t_b=t[k + 1],
                   exif_ratio=t[k + 1] / t[k], ratio=np.nan, ratio_lo=np.nan, ratio_hi=np.nan,
                   n_blocks=int(use.sum()), dev_pct=np.nan, measured=False)
        if use.sum() >= min_blocks:
            lr = np.log(b[use] / a[use])
            med = np.median(lr)
            mad = 1.4826 * np.median(np.abs(lr - med))
            keep = np.abs(lr - med) <= 4 * max(mad, 1e-6)
            av, bv, tv = a[use][keep].astype(np.float64), b[use][keep].astype(np.float64), tiles[use][keep]
            if keep.sum() >= min_blocks:
                sa = np.bincount(tv, av)
                sb = np.bincount(tv, bv)
                nz = np.bincount(tv) > 0
                sa, sb = sa[nz], sb[nz]
                ratio = sb.sum() / sa.sum()
                idx = rng.integers(0, len(sa), (n_boot, len(sa)))
                boot = sb[idx].sum(axis=1) / sa[idx].sum(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                row.update(ratio=float(ratio), ratio_lo=float(lo), ratio_hi=float(hi), n_blocks=int(keep.sum()),
                           dev_pct=float(100 * (ratio / row["exif_ratio"] - 1)), measured=True)
        rows.append(row)
    return pd.DataFrame(rows)


def effective_exposures(pairs, frames, ref_index):
    """Each frame's effective exposure time, by chaining measured neighbor ratios from a reference.

    The reference keeps its EXIF time (it sets the radiance scale); every other frame's time is
    the product of the pair ratios between it and the reference (exposure_ratios; a pair that was
    not measured uses its EXIF ratio). In logs the steps add, so with independent pair errors the
    log-variance of frame k is the sum over its steps of ((ln hi - ln lo) / (2 x 1.96))^2, giving
    a 95% interval exp(+/- 1.96 sqrt(sum)).

    Returns
    -------
    DataFrame, one row per frame: file, exif_s, effective_s, lo_s, hi_s, dev_pct
    (100 (effective / EXIF - 1)).
    """
    t = frames["exposure_s"].to_numpy(float)
    meas = pairs["measured"].to_numpy(bool)
    step = np.log(np.where(meas, pairs["ratio"], pairs["exif_ratio"]).astype(float))
    se2 = np.where(meas, ((np.log(pairs["ratio_hi"]) - np.log(pairs["ratio_lo"])) / (2 * 1.96)) ** 2, 0.0)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    cum_se2 = np.concatenate([[0.0], np.cumsum(se2)])
    log_t = np.log(t[ref_index]) + cum - cum[ref_index]
    var = np.abs(cum_se2 - cum_se2[ref_index])
    eff = np.exp(log_t)
    return pd.DataFrame(dict(file=frames["file"].to_numpy(), exif_s=t, effective_s=eff,
                             lo_s=np.exp(log_t - 1.96 * np.sqrt(var)), hi_s=np.exp(log_t + 1.96 * np.sqrt(var)),
                             dev_pct=100 * (eff / t - 1)))


def merge_radiance(aligned, frames, black, levels, clipped, K, read_e, method="inverse_variance",
                   taper_from=MERGE_TAPER_FROM, var_scale=None):
    """Weighted merge of an aligned bracket into a radiance map, per Bayer plane, with its noise.

    Every frame estimates the same light, E_j = z_j / Δt_j (z = DN above black), so a weighted
    mean of the frames is (Prof. James McNames, Lecture 14 and notebook A, part 3; the
    weighted-average radiance map of Debevec and Malik 1997, here on linear raw values, so no
    response curve is needed)
        Ê = sum_j w_j z_j / sum_j w_j Δt_j,
    over the frames where the block is not clipped (w_j = 0 there). Two weightings:
      "notebook"          w_j = taper_j: notebook A's sum z / sum Δt, with merge_taper at the top.
      "inverse_variance"  w_j = taper_j Δt_j / var_j, var_j = K Ê0_G Δt_j + (K read_e)^2 + 1/12:
                          each frame's estimate z_j / Δt_j weighted by 1 / its variance
                          (Δt_j^2 / var_j), the minimum-variance unbiased combination. With shot
                          noise alone var_j is proportional to Δt_j and this IS the notebook
                          weighting; read noise makes short frames count less in the dark, where
                          they add read noise but almost no light. Ê0 is the notebook pass, so
                          the weights do not depend on each frame's own noisy value (which would
                          bias the result low).
    The same weights are used for all four planes of a block, so the color does not shift
    between frames (tracker Q5): with one weight per frame, a frame that reads a factor (1 + e_j)
    off in every plane (an exposure-time error) scales R, G and B of the merge alike, and the
    ratios R:G:B stay exact. Weights computed per plane would mix those errors differently per
    plane and tint the result (simulated, R at a quarter of green: up to 0.13% for +/- 1% errors,
    0.6% for +/- 5%; small, but not exact). So var_j in the weights comes from the block's green, Ê0_G =
    (Ê0_G1 + Ê0_G2) / 2 (most light, best SNR). For R and B this is not quite the minimum
    variance: at a quarter of green's level, across this bracket's 14 doubling exposures, their
    variance is at most 3.6% (sd 1.8%) above the per-plane optimum, under 1% at half.
    Variance of the merge, per plane:
        var(Ê_c) = sum_j w_j^2 var_jc / (sum_j w_j Δt_j)^2,   var_jc from plane c's own Ê0,
    since the weights are shared but each plane's noise is its own.
    Where every frame is clipped (or has weight 0), Ê is the shortest frame's z / Δt, a lower
    bound (notebook A), and `ok` is False.

    Parameters
    ----------
    aligned : (N, 4, h, w) DN, aligned and sorted by exposure.  frames : DataFrame (exposure_s).
    black, levels : (4,) DN.  clipped : (N, h, w) bool (aligned_clipped_masks).
    K : DN per electron (per-pixel, PTC).  read_e : electrons.  method : as above.
    var_scale : (N,) factor on each frame's variance, resample_variance_factor(shifts) for
        aligned frames (default 1: frames used as recorded).

    Returns
    -------
    dict: E (4, h, w) float32, DN per second above black; var (4, h, w) float32, (DN/s)^2;
    ok (h, w) bool; longest (h, w) int16, index of the longest frame with weight > 0 (-1: none);
    n_used (h, w) int16; weight_share (N,) each frame's share of the total weight on green;
    and, so frame_consistency can rebuild each frame's weight: method, E0_green (h, w) (the
    notebook pass on green), den_green (h, w) (sum_j w_j Δt_j), var_scale (N,), taper_from.
    """
    t = frames["exposure_s"].to_numpy(float)
    b = np.asarray(black, np.float32).reshape(4, 1, 1)
    h, w = aligned.shape[2:]
    tapers = [merge_taper(f, black, levels, c, taper_from, smooth_sigma=MERGE_TAPER_SMOOTH)
              for f, c in zip(aligned, clipped)]

    def accumulate(weight_of):
        num = np.zeros((4, h, w), np.float64)
        den = np.zeros((4, h, w), np.float64)
        for j, f in enumerate(aligned):
            z = f.astype(np.float32) - b
            wj = weight_of(j, z)
            num += wj * z
            den += wj * t[j]
        return num, den

    num, den = accumulate(lambda j, z: tapers[j][None])
    fallback = (aligned[0].astype(np.float32) - b) / t[0]
    E0 = np.where(den > 0, num / np.maximum(den, 1e-300), fallback)
    read2 = (K * read_e) ** 2 + 1 / 12
    scale = np.ones(len(t)) if var_scale is None else np.asarray(var_scale, float)

    def frame_var(j):
        """(4, h, w): each plane's own variance in frame j, for the merge's predicted noise."""
        return scale[j] * (K * np.clip(E0, 0, None) * t[j] + read2)

    E0_g = np.clip((E0[1] + E0[2]) / 2, 0, None)

    def weight_var(j):
        """(h, w): frame j's variance on the block's green, shared by all four planes' weights."""
        return scale[j] * (K * E0_g * t[j] + read2)

    if method == "inverse_variance":
        weight = lambda j, z: (tapers[j] * t[j] / weight_var(j))[None] * np.ones((4, 1, 1))
    elif method == "notebook":
        weight = lambda j, z: tapers[j][None] * np.ones((4, 1, 1))
    else:
        raise ValueError(f"unknown merge method {method!r}")
    num, den = accumulate(weight)
    var_num = np.zeros((4, h, w), np.float64)
    longest = np.full((h, w), -1, np.int16)
    n_used = np.zeros((h, w), np.int16)
    share = np.zeros(len(t))
    for j in range(len(t)):
        wj = weight(j, None) * np.ones((4, 1, 1))
        var_num += wj ** 2 * frame_var(j)
        used = tapers[j] > 0
        longest[used] = j
        n_used += used
        share[j] = float((wj[1] * t[j]).sum())
    ok = den[1] > 0
    E = np.where(den > 0, num / np.maximum(den, 1e-300), fallback).astype(np.float32)
    # var_num / den^2 computed as (var_num / den) / den: where den is tiny but positive (a frame's
    # taper near the clip threshold), den^2 underflows to 0 and the one-step form gives 0 / 0.
    pos = den > 0
    var = np.divide(np.divide(var_num, den, out=np.zeros_like(var_num), where=pos), den,
                    out=np.full_like(var_num, np.nan), where=pos).astype(np.float32)
    return dict(E=E, var=var, ok=ok, longest=longest, n_used=n_used, weight_share=share / max(share.sum(), 1e-300),
                method=method, E0_green=E0_g.astype(np.float32), den_green=den[1].astype(np.float32),
                var_scale=scale, taper_from=taper_from)


def frame_consistency(aligned, frames, black, levels, merged, clipped, K, read_e, taper_from=MERGE_TAPER_FROM,
                      var_scale=None, return_map=False):
    """How far each frame departs from the merge, in units of its own noise (green planes).

    chi = (z_j - Ê Δt_j) / sd_j on the blocks where frame j is used (taper 1, at least
    DIM_ELECTRONS). Ê contains frame j itself, so the difference is smaller than frame j's own
    noise: with Ê = sum_k w_k z_k / D, D = sum_k w_k Δt_k,
        var(z_j - Δt_j Ê) = var_j - 2 Δt_j w_j var_j / D + Δt_j^2 var(Ê),
    var_j = var_scale_j (K Ê Δt_j + (K read_e)^2 + 1/12) and var(Ê) the merge's own (merged["var"]).
    With inverse-variance weights this is var_j (1 - s_j), s_j = w_j Δt_j / D the frame's share
    at that block. The weights are rebuilt exactly as merge_radiance made them (its method,
    E0_green, den_green, var_scale), so a frame that agrees with the merge reads RMS chi about 1
    whatever its share; dividing by sqrt(var_j) alone read 0.68 for the frame carrying most of
    the light, 1.05 for those carrying little. Blocks where the frame is the merge (residual
    variance under 1% of var_j) are left out: their difference is 0 by construction.
    Misalignment shows as large chi at edges, motion as large chi on the moving object, and a
    frame that reads low or high (exposure-time error, the green pull-down near saturation) as a
    mean chi away from 0.

    Returns
    -------
    DataFrame, one row per frame: file, exposure_s, n_blocks, mean_chi, rms_chi, p99_abs_chi.
    With return_map: (DataFrame, max_abs_chi), the second a (h, w) plane map of the largest |chi|
    over frames and both greens at each block (0 where no frame is used): where frames disagree
    with the merge beyond their noise, a map of possible motion, misalignment or a bad frame.
    """
    t = frames["exposure_s"].to_numpy(float)
    max_abs = np.zeros(aligned.shape[2:], np.float32) if return_map else None
    scale = np.ones(len(t)) if var_scale is None else np.asarray(var_scale, float)
    read2 = (K * read_e) ** 2 + 1 / 12
    w_scale = np.asarray(merged.get("var_scale", scale), float)
    method = merged.get("method", "inverse_variance")
    E0_g, D = merged.get("E0_green"), merged.get("den_green")
    rows = []
    for j, f in enumerate(aligned):
        taper = merge_taper(f, black, levels, clipped[j], merged.get("taper_from", taper_from),
                            smooth_sigma=MERGE_TAPER_SMOOTH)
        use = (taper >= 1) & merged["ok"]
        use &= electrons_per_pixel(f, black, K) >= DIM_ELECTRONS
        if E0_g is not None:
            wj = taper * (t[j] / (w_scale[j] * (K * E0_g * t[j] + read2)) if method == "inverse_variance" else 1.0)
            share = np.divide(wj * t[j], D, out=np.zeros_like(D), where=D > 0)
        chis = []
        for c in (1, 2):
            pred = merged["E"][c] * t[j]
            z = f[c].astype(np.float32) - black[c]
            var_j = scale[j] * (K * np.clip(pred, 0, None) + read2)
            if E0_g is not None:
                var_res = var_j - 2 * share * var_j + t[j] ** 2 * merged["var"][c]
                ok_c = use & (var_res > 0.01 * var_j)
            else:
                var_res, ok_c = var_j, use
            chi_c = (z - pred) / np.sqrt(np.where(ok_c, var_res, 1.0))
            chis.append(chi_c[ok_c])
            if return_map:
                np.maximum(max_abs, np.where(ok_c, np.abs(chi_c), 0), out=max_abs)
        chi = np.concatenate(chis)
        rows.append(dict(file=frames["file"].iloc[j], exposure_s=t[j], n_blocks=int(use.sum()),
                         mean_chi=float(chi.mean()) if chi.size else np.nan,
                         rms_chi=float(np.sqrt((chi ** 2).mean())) if chi.size else np.nan,
                         p99_abs_chi=float(np.percentile(np.abs(chi), 99)) if chi.size else np.nan))
    return (pd.DataFrame(rows), max_abs) if return_map else pd.DataFrame(rows)


def radiance_rgb(E_planes, wb_gains, A, demosaic="bilinear"):
    """The merged Bayer planes as one linear sRGB radiance image (no clipping, no tone curve).

    White balance gains on the planes (no cap: an HDR value is not clipped at 1), demosaic, then
    the camera -> linear sRGB matrix A (Project 1 color step), via Project 2's ISP functions
    (isp.wb_gains4, demosaic_planes, color_correct). Bilinear demosaicing by default: it is a
    positive combination of neighbors, so a 10^4:1 edge at a bulb cannot overshoot below 0, as
    MHC's gradient correction does. Negative values from the matrix (out-of-gamut colors) are
    set to 0.

    Returns
    -------
    float32 (2h, 2w, 3), linear sRGB, in DN per second (green scale).
    """
    rgb = isp.demosaic_planes(np.asarray(E_planes, np.float32) * isp.wb_gains4(wb_gains), demosaic)
    return np.clip(isp.color_correct(rgb, A), 0, None).astype(np.float32)


REC709 = np.array([0.2126, 0.7152, 0.0722], np.float32)   # linear sRGB -> luminance Y


def log_average(Y, eps=1e-9):
    """Geometric mean of the positive values of Y: exp(mean(log Y)). Reinhard et al.'s "key" of the scene.

    Reinhard et al. 2002; as in Prof. James McNames' notebook A, part 4.
    """
    Y = np.asarray(Y, np.float64)
    return float(np.exp(np.mean(np.log(Y[Y > 0] + eps))))


def reinhard_global(rgb, key=0.18, white=None, s=None):
    """Reinhard et al.'s global tone map, d = sE / (1 + sE), applied to luminance; colors kept.

    Math (Reinhard, Stark, Shirley and Ferwerda 2002, eq. 1-4; notebook A, part 4):
        s   = key / exp(mean(log Y))       the scene's log-average maps to `key` (0.18, middle gray)
        L   = s Y
        L_d = L / (1 + L)                  white = None: every radiance reaches the display, < 1
        L_d = L (1 + L / L_w^2) / (1 + L)  white given: L_w = s white maps to exactly 1 (burns out)
    Each pixel's RGB is scaled by L_d / Y, so its chromaticity (the ratios R:G:B) is unchanged;
    a saturated color whose largest channel passes 1 is clipped there. The local contrast left
    at radiance Y is the curve's log-log slope, d log L_d / d log Y = 1 / (1 + L) (tone_slope):
    1 in the shadows, 1/2 at L = 1, and toward 0 in the brightest areas, which is why a global
    curve flattens the lights.

    Attribution: d = sE / (1 + sE) with s from the log-average, as in Professor James McNames'
    notebook 14_computational_photography_a (part 4), extended here to color by luminance.

    Parameters
    ----------
    rgb : (..., 3) linear sRGB radiance (any scale).
    key : display value of the log-average luminance (before the sRGB curve).
    white : radiance (same units as rgb) mapped to display 1, or None.
    s : scale to use instead of key / log-average (to draw one image's curve on other values).

    Returns
    -------
    dict: rgb (display-linear, 0..1, apply psu.linear_to_srgb to view), s, log_average, Y (input
    luminance), Ld (display luminance).
    """
    rgb = np.asarray(rgb, np.float32)
    Y = rgb @ REC709
    s = key / log_average(Y) if s is None else s
    L = s * Y.astype(np.float64)
    Ld = L / (1 + L) if white is None else L * (1 + L / (s * white) ** 2) / (1 + L)
    ratio = np.where(Y > 0, Ld / np.where(Y > 0, Y, 1), 0)
    out = np.clip(rgb * ratio[..., None], 0, 1).astype(np.float32)
    return dict(rgb=out, s=float(s), log_average=key / s, Y=Y, Ld=Ld.astype(np.float32))


def tone_slope(L, white_L=None):
    """Log-log slope d log L_d / d log L of reinhard_global's curve at scaled radiance L = sY.

    Basic curve: L_d = L / (1 + L)  ->  slope 1 / (1 + L).
    With white:  L_d = L (1 + L / Lw^2) / (1 + L)  ->  slope 1 + (L / Lw^2) / (1 + L / Lw^2) - L / (1 + L).
    1 = scene contrast kept as is; 0.1 = a 10% step in radiance shows as a 1% step on the display.
    """
    L = np.asarray(L, np.float64)
    if white_L is None:
        return 1 / (1 + L)
    q = L / white_L ** 2
    return 1 + q / (1 + q) - L / (1 + L)


def linear_display(rgb, Y_white):
    """Linear scaling so luminance Y_white reaches display 1.

    Prof. James McNames' notebook A, part 4 (the "linear, set for the window / the room" panels).
    """
    return np.clip(np.asarray(rgb, np.float32) / Y_white, 0, 1)


# ---------------------------------------------------------------------------
# Exposure fusion (Mertens, Kautz and Van Reeth 2007), notebook A parts 1, 5 and 6
# ---------------------------------------------------------------------------

LUMA601 = np.array([0.299, 0.587, 0.114], np.float32)    # gray of gamma-encoded RGB (cv2 BGR2GRAY)


def gaussian_pyramid(img, levels):
    """[G_0 = img, G_1, ..., G_{levels-1}], each the last smoothed by the 5-tap binomial kernel and halved (cv2.pyrDown).

    Burt and Adelson 1983. Attribution: Prof. James McNames, notebook
    14_computational_photography_a, part 1.
    """
    g = [img]
    for _ in range(levels - 1):
        g.append(cv2.pyrDown(g[-1]))
    return g


def laplacian_pyramid(img, levels):
    """L_l = G_l - expand(G_{l+1}) for l < levels - 1, and L_top = G_top; expand = cv2.pyrUp.

    The pyramid holds 4/3 as many numbers as the image and rebuilds it exactly (collapse), so a
    band-by-band blend loses nothing (Burt and Adelson 1983). Attribution: Prof. James McNames,
    notebook A, part 1.
    """
    g = gaussian_pyramid(img, levels)
    expand = lambda small, big: cv2.pyrUp(small, dstsize=(big.shape[1], big.shape[0]))
    return [g[k] - expand(g[k + 1], g[k]) for k in range(levels - 1)] + [g[-1]]


def collapse(lap):
    """Rebuild an image from its Laplacian pyramid: start at L_top = G_top, then G_l = L_l + expand(G_{l+1}).

    Burt and Adelson 1983. Attribution: Prof. James McNames, notebook A, part 1.
    """
    img = lap[-1]
    for L in reversed(lap[:-1]):
        img = cv2.pyrUp(img, dstsize=(L.shape[1], L.shape[0])) + L
    return img


def mertens_weight(I, wc=1.0, ws=1.0, we=1.0, blur=1.0, floor=0.01, sigma=0.2):
    """Unnormalized exposure-fusion weight of one display image: C^wc S^ws X^we.

    Math (Mertens et al. 2007; notebook A part 5, Prof. James McNames):
        C = |Laplacian(gray)| (+ floor), the 3 x 3 kernel [0 1 0; 1 -4 1; 0 1 0] on the luma
            (Rec. 601 weights, as cv2's BGR2GRAY), after a Gaussian blur of `blur` px so noise
            does not count as detail; `floor` lets X decide where every exposure is flat.
        S = standard deviation of R, G, B (saturation; the paper's term, absent in the gray notebook).
        X = prod over channels exp(-(I_c - 0.5)^2 / (2 sigma^2)), well-exposedness: 1 at mid-gray,
            small near 0 and 1 (sigma = 0.2: the notebook's 0.08 = 2 sigma^2).
    blur = 0 and floor = 0 give OpenCV's MergeMertens (tested against it).

    Parameters
    ----------
    I : (h, w, 3) float32 display image, 0..1, gamma-encoded.
    wc, ws, we : exponents (0 removes a term).

    Returns
    -------
    (h, w) float32 weight, >= 1e-12.
    """
    I = np.asarray(I, np.float32)
    gray = I @ LUMA601
    if blur > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), blur)
    C = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=1)) + floor
    S = I.std(axis=-1)
    X = np.prod(np.exp(-(I - 0.5) ** 2 / (2 * sigma ** 2)), axis=-1)
    return (C ** wc * S ** ws * X ** we + 1e-12).astype(np.float32)


def pyramid_levels(shape):
    """OpenCV's MergeMertens level count: floor(log2(min(h, w))) + 1 (its maxlevel plus the base)."""
    return int(np.log(min(shape[:2])) / np.log(2)) + 1


def exposure_fusion(get_image, n, levels=None, smooth_sigma=None, **weight_kw):
    """Exposure fusion of n display images, band by band, plus the notebook's two simpler blends.

    Math (Mertens et al. 2007; notebook A part 6, Prof. James McNames): with W_j = w_j / sum_k w_k
    (mertens_weight), level l of the result's Laplacian pyramid is
        L^F_l = sum_j G_l{W_j} L_l{I_j},
    then collapse. Weights change sharply from pixel to pixel; blended at full resolution they
    leave seams and halos ("pixel by pixel", sum_j W_j I_j), and smoothed by one Gaussian
    ("weights smoothed", sum_j blur(W_j) I_j / sum_j blur(W_j)) they blur the seams into halos;
    blending each band with weights as smooth as that band avoids both.

    Images are made twice, by get_image(j), so only one is in memory at a time (a 12 MP
    bracket of 15 is 2.2 GB as float32): pass 1 sums the weights, pass 2 blends.

    Parameters
    ----------
    get_image : callable j -> (h, w, 3) float32 display image, 0..1.
    n : number of images.
    levels : pyramid levels; None = pyramid_levels (OpenCV's choice).
    smooth_sigma : Gaussian sigma for "weights smoothed", px; None = 8 px per 512 px of width
        (the notebook's 8 px at 512).
    weight_kw : passed to mertens_weight.

    Returns
    -------
    dict: fused (band by band, clipped 0..1), naive, smoothed, winner ((h, w) index of the
    largest weight), share ((n,) each image's share of all the weight).
    """
    first = get_image(0)
    h, w = first.shape[:2]
    levels = levels or pyramid_levels(first.shape)
    smooth_sigma = smooth_sigma or 8.0 * w / 512
    total = np.zeros((h, w), np.float32)
    best = np.full((h, w), -1.0, np.float32)
    winner = np.zeros((h, w), np.int16)
    for j in range(n):
        wj = mertens_weight(first if j == 0 else get_image(j), **weight_kw)
        total += wj
        better = wj > best
        winner[better], best[better] = j, wj[better]
    del best
    fused = naive = smoothed = smooth_den = None
    share = np.zeros(n)
    for j in range(n):
        I = first if j == 0 else get_image(j)
        Wj = mertens_weight(I, **weight_kw) / total
        share[j] = float(Wj.mean())
        part = [g[..., None] * l for g, l in zip(gaussian_pyramid(Wj, levels), laplacian_pyramid(I, levels))]
        Ws = cv2.GaussianBlur(Wj, (0, 0), smooth_sigma)
        if fused is None:
            fused, naive, smoothed, smooth_den = part, Wj[..., None] * I, Ws[..., None] * I, Ws
        else:
            fused = [f + p for f, p in zip(fused, part)]
            naive += Wj[..., None] * I
            smoothed += Ws[..., None] * I
            smooth_den += Ws
        first = None
    return dict(fused=np.clip(collapse(fused), 0, 1).astype(np.float32), naive=np.clip(naive, 0, 1),
                smoothed=np.clip(smoothed / smooth_den[..., None], 0, 1).astype(np.float32), winner=winner,
                share=share / share.sum())


def virtual_exposure_stops(Y, key=0.18, step=2.0, lo_pct=1.0, hi_pct=99.9, target=None):
    """Exposure offsets k (stops) for virtual exposures s 2^k E of a radiance map.

    s = key / exp(mean ln Y) (Reinhard's scale, reinhard_global). The brightest exposure brings the
    lo_pct percentile of Y to `target` (display-linear, before the sRGB curve); the darkest brings
    the hi_pct percentile there. Between them, one exposure every `step` stops, ends included, so
    every part of the scene is mid-gray in at least one exposure to within step / 2 stops.

    target = None: sRGB mid-gray, srgb_to_linear(0.5) = 0.214 linear (psu.srgb_to_linear, Prof.
    James McNames' psu_imaging). Mid-gray here means where mertens_weight's well-exposedness
    peaks, and it is computed on the gamma-encoded image, at encoded 0.5; a linear 0.5 encodes
    to 0.735, about 1.2 stops brighter, where that weight is already down to 0.5.

    Returns
    -------
    (s, ks) : the base scale and the (n,) offsets, darkest exposure first.
    """
    target = float(psu.srgb_to_linear(0.5)) if target is None else target
    s = key / log_average(Y)
    pos = np.asarray(Y)[np.asarray(Y) > 0]
    lo, hi = np.percentile(pos, [lo_pct, hi_pct])
    k_dark, k_bright = np.log2(target / (s * hi)), np.log2(target / (s * lo))
    n = max(2, int(np.ceil((k_bright - k_dark) / step)) + 1)
    return float(s), np.linspace(k_dark, k_bright, n)


def virtual_exposure(rgb, s, k):
    """One virtual exposure of a linear radiance image: sRGB(clip(s 2^k rgb, 0, 1)), float32 0..1.

    The sRGB curve is psu.linear_to_srgb (Prof. James McNames' psu_imaging); the exposure is
    notebook A's display(z / FULL), applied to the radiance map at scale s 2^k.

    Unlike a real frame it has the merge's low noise, no misalignment and no clip mismatch between
    channels; it clips only where s 2^k rgb passes 1, as a camera would at that exposure.
    """
    return psu.linear_to_srgb(np.clip(np.asarray(rgb, np.float32) * np.float32(s * 2.0 ** k), 0, 1)).astype(np.float32)


def local_tonemap_fusion(rgb, key=0.18, step=2.0, ws=0.0, **fusion_kw):
    """Local tone map: exposure fusion (exposure_fusion) of virtual exposures of the radiance map.

    Math: I_k = virtual_exposure(rgb, s, k) for k from virtual_exposure_stops, then Mertens et
    al.'s band-by-band blend, L^F_l = sum_k G_l{W_k} L_l{I_k}. Each area comes mostly from the
    exposure that puts it near mid-gray with the most contrast, and a Laplacian band of the result
    takes its weights at that band's scale. So fine detail keeps nearly the contrast of the exposure
    that shows it best (a slope near 1 in log terms), while large areas are pulled toward
    mid-gray: a local operator, where reinhard_global uses one curve for every pixel. The pyramid's
    coarsest levels carry the large-scale brightness, so the order of bright and dark areas is kept
    but compressed.

    Weights: contrast x well-exposedness, no saturation term by default (ws = 0), as in the gray
    notebook. Every unclipped virtual exposure has the same chromaticity, so saturation could only
    tell clipped from unclipped, which well-exposedness already does; and on a gray or white area
    S = 0 makes every exposure's weight 0 (1e-12), so the blend becomes a plain average that leans
    on the overexposed ones (simulated, a window 10 stops above a room: 0.45 of its texture kept
    with the term, 0.66 without, Reinhard's curve 0.15; before patch 036 moved the virtual
    exposures to sRGB mid-gray, 0.19 against 0.77, the window fused to 0.95 of white).

    Attribution: the fusion is Prof. James McNames' notebook A (parts 5 and 6);
    applying it to virtual exposures of the radiance map is this project's local tone map.

    Returns
    -------
    exposure_fusion's dict, plus s and ks (the virtual exposures, stops).
    """
    Y = np.asarray(rgb, np.float32) @ REC709
    s, ks = virtual_exposure_stops(Y, key, step)
    res = exposure_fusion(lambda j: virtual_exposure(rgb, s, ks[j]), len(ks), ws=ws, **fusion_kw)
    res.update(s=s, ks=ks)
    return res


def detail_kept(Y_scene, Y_display, bands, sigma=4.0, eps=1e-6):
    """Share of fine-scale (local) contrast a tone map keeps, per brightness band.

    Math: local contrast in log terms, d = ln Y - G_sigma * ln Y (the image minus its Gaussian blur
    at `sigma` px, so detail finer than about sigma). Per band b,
        kept_b = sqrt(mean_b d_display^2 / mean_b d_scene^2),
    with Y_display the display-linear luminance (before the sRGB curve). Any curve Y_d = c Y^g keeps
    g of the detail everywhere (a linear map: 1); reinhard_global keeps about its log-log slope
    1 / (1 + sY) (tone_slope); a clipped area keeps 0. Sensor noise counts as detail in both
    images, so in the darkest band the number mixes detail and noise.

    Parameters
    ----------
    Y_scene, Y_display : (h, w) luminance, any scale; Y_display 0..1 linear.
    bands : (h, w) int band index, -1 = not used.

    Returns
    -------
    (n_bands,) array (NaN for an empty band).
    """
    ls = np.log(np.maximum(np.asarray(Y_scene, np.float32), eps))
    ld = np.log(np.maximum(np.asarray(Y_display, np.float32), eps))
    ds = ls - cv2.GaussianBlur(ls, (0, 0), sigma)
    dd = ld - cv2.GaussianBlur(ld, (0, 0), sigma)
    out = np.full(int(bands.max()) + 1, np.nan)
    for b in range(len(out)):
        m = bands == b
        if m.sum() > 0 and np.mean(ds[m] ** 2) > 0:
            out[b] = float(np.sqrt(np.mean(dd[m] ** 2) / np.mean(ds[m] ** 2)))
    return out


def frame_display(planes, black, span, gains, A):
    """One raw frame as a display image for fusion: the camera's own exposure, developed, gamma-encoded.

    (planes - black) / span puts the clip threshold at 1; white balance with the cap at 1
    (isp.white_balance_planes: clipped highlights stay neutral, not pink), bilinear demosaic, the
    camera -> linear sRGB matrix A, clip to 0..1, then the sRGB curve (psu.linear_to_srgb), as
    Prof. James McNames' notebook A (part 5), I_j = display(z / FULL), but in color.

    Returns
    -------
    (2h, 2w, 3) float32, 0..1.
    """
    z = (np.asarray(planes, np.float32) - np.asarray(black, np.float32).reshape(4, 1, 1)) / span
    wb = isp.white_balance_planes(np.clip(z, 0, None), gains, cap=1.0)
    rgb = isp.color_correct(isp.demosaic_planes(wb, "bilinear"), A)
    return psu.linear_to_srgb(np.clip(rgb, 0, 1)).astype(np.float32)


def export_bracket_crops(planes, frames, crops, margin=8):
    """Cut the same window out of every frame of a bracket, for a committed sample (no full frame).

    Each crop is cut from the raw (unaligned) Bayer planes, so the sample is exactly what
    load_bracket would give for that region and every step can run on it unchanged. A `margin`
    of plane pixels is kept around the requested window (clamped at the frame edge) so that
    alignment shifts of a pixel or two stay inside real data.

    Only the crops are written: no other part of the frame, no thumbnail, and no EXIF beyond
    the fields in the sidecar (file names, exposure times, ISO, white level). The sidecar
    records where each crop came from, so results on the sample can be traced back to the full
    frame.

    Parameters
    ----------
    planes : (N, 4, h, w) uint16 DN, sorted by exposure (load_bracket).
    frames : DataFrame from load_bracket.
    crops : dict name -> (row, col, height, width) in sensor pixels.
    margin : plane pixels added on every side.

    Returns
    -------
    dict name -> (stack uint16 (N, 4, h', w'), info dict, JSON-serializable).
    """
    H, W = planes.shape[2:]
    out = {}
    for name, rect in crops.items():
        rs, cs = sensor_to_plane(rect)
        r0, r1 = max(rs.start - margin, 0), min(rs.stop + margin, H)
        c0, c1 = max(cs.start - margin, 0), min(cs.stop + margin, W)
        stack = np.ascontiguousarray(planes[:, :, r0:r1, c0:c1]).astype(np.uint16)
        info = {"crop": name, "requested_sensor_rect": [int(v) for v in rect],
                "plane_origin_row_col": [int(r0), int(c0)], "plane_shape": [int(r1 - r0), int(c1 - c0)],
                "margin_plane_px": int(margin), "layout": "(frame, plane R G1 G2 B, row, col), raw DN, unaligned",
                "full_plane_shape": [int(H), int(W)], "files": frames["file"].tolist(),
                "exposure_s": [float(t) for t in frames["exposure_s"]], "iso": int(frames["iso"].iloc[0]),
                "white_level": float(frames["white_level"].iloc[0])}
        out[name] = (stack, info)
    return out


def load_bracket_sample(path):
    """Read a committed bracket crop (export_bracket_crops, sample_data.save_burst_sample).

    Returns
    -------
    planes : uint16 (N, 4, h, w), raw DN, sorted by exposure.
    frames : DataFrame like load_bracket's: file, exposure_s, iso, white_level.
    info : the sidecar dict.
    """
    stack, info = sd.load_burst_sample(path)
    frames = pd.DataFrame(dict(file=info["files"], exposure_s=info["exposure_s"], iso=info["iso"],
                               white_level=info["white_level"]))
    return stack, frames, info


# ---------------------------------------------------------------------------- noise and dynamic range

def merged_snr(E, times, K, c_dn2, span_dn):
    """SNR of the inverse-variance merge at radiance E (DN per second above black), per pixel.

    With every frame j where E Δt_j is under the clip span usable, and inverse-variance weights
    (merge_radiance), var(Ê) = 1 / sum_j (Δt_j^2 / var_j), var_j = K E Δt_j + c (shot + read, DN^2),
    so SNR = E sqrt(sum_j Δt_j^2 / var_j). The taper near the top of the range and resampling
    are left out: this is the bracket's capability, not one pixel's history. Extends Prof. James
    McNames' merged noise (notebook A, part 3: sqrt(sum z + n read^2) / sum z for the plain sum)
    to inverse-variance weights.

    Parameters
    ----------
    E : array of radiances, DN/s.  times : exposure times, s.  K : DN per electron.
    c_dn2 : read-noise variance, DN^2 (plus 1/12 for quantization if wanted).  span_dn : clip span.

    Returns
    -------
    array like E.
    """
    E = np.asarray(E, float)[..., None]
    t = np.asarray(times, float)
    usable = E * t <= span_dn
    info = np.where(usable, t ** 2 / (K * np.clip(E, 0, None) * t + c_dn2), 0).sum(axis=-1)
    return E[..., 0] * np.sqrt(info)


def merged_dynamic_range(times, K, c_dn2, span_dn, target_snr=1.0, n_grid=4000):
    """Dynamic range of the merged bracket: log2(E_max / E_floor), in stops.

    E_max = span / min Δt: the brightest radiance the shortest frame records without clipping.
    E_floor = the smallest radiance where merged_snr reaches target_snr (found on a log grid of
    n_grid points, interpolated in log E). The single-frame counterpart is
    noise_measurement.dynamic_range_at_snr (Project 1), which this reduces to for one frame.
    Read-noise limit, as a check: E_floor = target sqrt(c / sum Δt^2), so the gain over the
    longest frame alone is log2(max Δt / min Δt) + log2(sqrt(sum Δt^2) / max Δt).

    Returns
    -------
    dict: stops, e_max, e_floor (DN/s).
    """
    t = np.asarray(times, float)
    e_max = span_dn / t.min()
    grid = np.geomspace(e_max * 1e-12, e_max, n_grid)
    snr = merged_snr(grid, t, K, c_dn2, span_dn)
    k = int(np.argmax(snr >= target_snr))
    if snr[k] < target_snr:
        return dict(stops=np.nan, e_max=e_max, e_floor=np.nan)
    if k == 0:
        floor = grid[0]
    else:
        f = (np.log(target_snr) - np.log(snr[k - 1])) / (np.log(snr[k]) - np.log(snr[k - 1]))
        floor = float(np.exp(np.log(grid[k - 1]) + f * (np.log(grid[k]) - np.log(grid[k - 1]))))
    return dict(stops=float(np.log2(e_max / floor)), e_max=float(e_max), e_floor=floor)


def dynamic_range_with_ci(times, K, K_sd, read_e, read_sd_e, span_dn, target_snr, n_draws=2000, seed=0):
    """Single-frame and merged dynamic range, each with a 95% interval from the noise-model fit.

    K and read noise are drawn from normals with the photon transfer fit's standard errors
    (calibration/noise_model.csv: K_sd, read_sd_e) and both ranges recomputed per draw; the
    interval is the 2.5-97.5 percentile. They are drawn independently, though both come from one
    straight-line fit (slope K, intercept c = (K read)^2) and so are correlated; the calibration
    keeps no covariance. Any correlation, -1 to +1, changes the spread of a sum or difference of
    the two terms by at most a factor sqrt(2), so these intervals (about +/- 0.02 stops) are at
    most about 1.4x too narrow or wide. Single frame: noise_measurement.dynamic_range_at_snr
    (Project 1's method). The black level and span are taken as exact (their errors are under
    0.1 DN, far below these terms).

    Returns
    -------
    dict: single, merged (stops), single_ci, merged_ci, gain, gain_ci (stops), e_floor, e_max (merged, DN/s).
    """
    def both(k, r):
        c = (k * r) ** 2 + 1 / 12
        return (nm.dynamic_range_at_snr(span_dn, k, c, target_snr),
                merged_dynamic_range(times, k, c, span_dn, target_snr, n_grid=1500)["stops"])
    rng = np.random.default_rng(seed)
    single, merged = both(K, read_e)
    m = merged_dynamic_range(times, K, (K * read_e) ** 2 + 1 / 12, span_dn, target_snr)
    draws = np.array([both(k, r) for k, r in zip(rng.normal(K, K_sd, n_draws), rng.normal(read_e, read_sd_e, n_draws))])
    ci = np.percentile(draws, [2.5, 97.5], axis=0)
    gains = draws[:, 1] - draws[:, 0]
    return dict(single=single, merged=m["stops"], single_ci=tuple(ci[:, 0]), merged_ci=tuple(ci[:, 1]),
                gain=m["stops"] - single, gain_ci=tuple(np.percentile(gains, [2.5, 97.5])),
                e_floor=m["e_floor"], e_max=m["e_max"])


def burst_outlier_scores(paths, black, factor=8):
    """How far each frame of a burst departs from the burst's median, to find frames that changed.

    Each frame's mean green above black is shrunk by `factor` (block means), and the frame's
    score is the mean |frame - median over frames| over the image, divided by the median of
    those scores. A frame with something extra in it (a car's lights) scores well above 1;
    noise alone scores about 1. Frames are read one at a time (Project 2's load_rggb_planes_dn).

    Returns
    -------
    DataFrame in file-name (capture) order: file, exposure_s, iso, score.
    """
    small, rows = [], []
    for p in sorted(paths, key=lambda q: Path(q).name):
        planes = bu.load_rggb_planes_dn(p)[0].astype(np.float32)
        g = (planes[1] - black[1] + planes[2] - black[2]) / 2
        h, w = (g.shape[0] // factor) * factor, (g.shape[1] // factor) * factor
        small.append(g[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3)))
        m = meta.raw_metadata(p)
        rows.append(dict(file=Path(p).name, exposure_s=float(m["exposure_s"]), iso=m["iso"]))
    small = np.stack(small)
    dev = np.abs(small - np.median(small, axis=0)).mean(axis=(1, 2))
    df = pd.DataFrame(rows)
    df["score"] = dev / np.median(dev)
    return df


def reference_from_burst(paths):
    """Align and average a tripod burst: the many-frame reference (Project 2's average_burst_planes).

    Frames are read one at a time in file-name (capture) order, aligned to the first by phase
    correlation on G1 and averaged, with even and odd half means for the residual noise
    (burst.half_split_sigma). Raw DN, black not removed.

    Returns
    -------
    dict from burst.average_burst_planes (mean, mean_even, mean_odd, n, n_even, n_odd, shifts, ...).
    """
    ordered = sorted(paths, key=lambda q: Path(q).name)
    return bu.average_burst_planes(bu.load_rggb_planes_dn(p)[0] for p in ordered)


def residual_shift_field(img_a, img_b, dx, dy, tiles=(4, 4), floor_px=0.2, max_disagree=0.5):
    """How far each part of img_b still sits from img_a after one global shift (dx, dy): a map, px.

    Why. register_reference fits one translation, and its rigid check allows the four quadrants
    to differ by up to 1 px. A rotation, a small zoom or parallax between two tripod set-ups
    leaves parts of the image off by a few tenths of a pixel even when the global shift is
    right (the reshoot: quadrant spread 0.76 px). flat_mask needs that local residual, not a
    single number.

    Method. img_b is first moved by the global shift (Fourier, all-pass: burst.undo_shift with
    FOURIER, as the reference itself is moved), so what is left in each tile is the residual
    alone; measuring the full shift per tile instead would lose part of each small tile's overlap
    to the global shift and bias it (simulated: 0.3-0.9 px read on a pure translation). The
    images are then cut into tiles[0] x tiles[1] tiles; each tile's residual is
    cross_correlation_shift, checked by phase correlation (burst.estimate_shift). A tile where the two estimators differ by more than max_disagree px
    (too little texture for a shift) is unreliable and gets the largest reliable residual
    (cautious). Two maps of the residual's size are made and the larger taken at every pixel:
      * the tile magnitudes interpolated bilinearly (cv2.resize, tile centres to pixel centres,
        constant beyond the outer centres): follows any smooth field, parallax included;
      * an affine fit to the reliable tiles' residual vectors, r(x, y) = A [x, y, 1] (least
        squares, 6 parameters): rotation, zoom and shear are exactly affine, and it extrapolates
        to the corners, where the residual of a rotation is largest and the constant edge of
        the interpolation would understate it (simulated 0.5-0.6 degrees: flat-block ratio 1.15-
        1.34 without it).
    `floor_px` is the least residual assumed anywhere (the estimators' own error).

    Parameters
    ----------
    img_a, img_b : (h, w) float images of the same scene (common_range_pair output, b unshifted).
    dx, dy : the global shift of b relative to a (register_reference).
    tiles : (rows, cols).  floor_px, max_disagree : px.

    Returns
    -------
    dict: tiles (DataFrame: row0, col0, height, width, dx, dy, res_dx, res_dy, residual_px,
    disagree_px, reliable), magnitude ((h, w) float32 px, >= floor_px).
    """
    h, w = img_a.shape
    ny, nx = tiles
    b_moved = bu.undo_shift(np.asarray(img_b, np.float32), dx, dy, bu.FOURIER)
    rows, mags = [], np.zeros((ny, nx), np.float32)
    for i in range(ny):
        for j in range(nx):
            r0, r1 = i * h // ny, (i + 1) * h // ny
            c0, c1 = j * w // nx, (j + 1) * w // nx
            ta, tb = img_a[r0:r1, c0:c1], b_moved[r0:r1, c0:c1]
            rx, ry = cross_correlation_shift(ta, tb)
            px, py, _ = bu.estimate_shift(ta, tb)
            disagree = float(max(abs(px - rx), abs(py - ry)))
            rows.append(dict(row0=r0, col0=c0, height=r1 - r0, width=c1 - c0, dx=dx + rx, dy=dy + ry, res_dx=rx, res_dy=ry,
                             residual_px=float(np.hypot(rx, ry)), disagree_px=disagree,
                             reliable=bool(disagree <= max_disagree)))
            mags[i, j] = np.hypot(rx, ry)
    df = pd.DataFrame(rows)
    ok = df["reliable"].to_numpy().reshape(ny, nx)
    fill = float(mags[ok].max()) if ok.any() else floor_px * 5
    mags = np.where(ok, mags, fill).astype(np.float32)
    field = cv2.resize(mags, (w, h), interpolation=cv2.INTER_LINEAR)
    rel = df[df["reliable"]]
    if len(rel) >= 3:
        X = np.c_[rel["col0"] + rel["width"] / 2, rel["row0"] + rel["height"] / 2, np.ones(len(rel))]
        coef, *_ = np.linalg.lstsq(X, rel[["res_dx", "res_dy"]].to_numpy(), rcond=None)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ax = coef[0, 0] * xx + coef[1, 0] * yy + coef[2, 0]
        ay = coef[0, 1] * xx + coef[1, 1] * yy + coef[2, 1]
        field = np.maximum(field, np.hypot(ax, ay))
    return dict(tiles=df, magnitude=np.maximum(field, floor_px).astype(np.float32))


def flat_mask(R, var, shift_px=0.2, share=0.5, sigma=1.0):
    """Blocks where a small misregistration cannot add much error: flat compared with the noise.

    A residual shift d of one image against the other changes each pixel by about d |grad R|
    (first-order Taylor), an error that grows with edge steepness and so with brightness at a
    lit edge. A block counts as flat if that error is at most `share` of the noise sd:
        (shift_px |grad R|)^2 <= share^2 var
    so it adds at most share^2 (25% at 0.5) to the variance, and measured / predicted noise there
    can read at most sqrt(1 + share^2) (1.12) from misregistration alone. |grad R| is taken on R
    smoothed by a Gaussian of `sigma` px (Sobel, scaled to DN per px) so the reference's own noise
    does not mark flat blocks as edges.

    Parameters
    ----------
    R : (h, w) reference, DN.  var : (h, w) predicted variance of the comparison, DN^2.
    shift_px : residual misregistration to protect against, px: a number, or an (h, w) map
        (residual_shift_field's magnitude).  share : allowed error / noise sd.

    Returns
    -------
    (h, w) bool, True = flat.
    """
    Rs = cv2.GaussianBlur(np.asarray(R, np.float32), (0, 0), sigma)
    gx = cv2.Sobel(Rs, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(Rs, cv2.CV_32F, 0, 1, ksize=3) / 8
    return (shift_px ** 2) * (gx ** 2 + gy ** 2) <= share ** 2 * np.asarray(var, np.float32)


def compare_to_reference(pred, R, var_pred, var_R, bands, n_boot=1000, tile=32, seed=0):
    """Merged radiance against a many-frame reference, per brightness band, with bootstrap CIs.

    pred = Ê Δt_ref (what the merge says the reference exposure recorded) and R = the reference
    mean, both DN above black, on the blocks of each band. Per band:
      bias       sum(pred - R) / sum R: an exposure-time or linearity error, in %;
      measured   sd of the merge's error: sqrt(mean((pred' - R)^2) - mean(var_R)) / mean R, with
                 pred' = pred scaled to remove the band's bias, var_R the reference's residual
                 variance per pixel (half split);
      predicted  sqrt(mean var_pred) / mean pred, from the noise model (merge_radiance);
      ratio      measured / predicted (1 = the noise model is right; above 1 = errors the noise
                 model does not hold: misalignment, motion, nonlinearity).
    95% CIs by resampling tile x tile blocks of the image within the band (the pixels are not
    independent; tiles are closer to it).

    Parameters
    ----------
    pred, R, var_pred, var_R : 2-D arrays, DN and DN^2.  bands : 2-D int, band index, -1 = not used.

    Returns
    -------
    DataFrame, one row per band: band, n, mean_dn, bias_pct (+ ci), measured_pct (+ ci),
    predicted_pct, reference_pct (the reference's own noise), ratio (+ ci).
    """
    rng = np.random.default_rng(seed)
    h, w = R.shape
    tiles = (np.arange(h)[:, None] // tile) * ((w + tile - 1) // tile) + np.arange(w)[None, :] // tile
    rows = []
    for b in range(bands.max() + 1):
        m = bands == b
        if m.sum() < 100:
            continue
        df = pd.DataFrame(dict(t=tiles[m], p=pred[m].astype(float), r=R[m].astype(float),
                               vp=var_pred[m].astype(float), vr=var_R[m].astype(float)))
        g = df.groupby("t").agg(p=("p", "sum"), r=("r", "sum"), vp=("vp", "sum"), vr=("vr", "sum"), n=("p", "size"))
        df["p2"], df["pr"], df["r2"] = df.p ** 2, df.p * df.r, df.r ** 2
        g2 = df.groupby("t").agg(p2=("p2", "sum"), pr=("pr", "sum"), r2=("r2", "sum"))
        g = g.join(g2)

        def stats(s):
            scale = s.r.sum() / s.p.sum()
            mse = (scale ** 2 * s.p2.sum() - 2 * scale * s.pr.sum() + s.r2.sum()) / s.n.sum()
            meanR, meanP = s.r.sum() / s.n.sum(), s.p.sum() / s.n.sum()
            # pred' = scale pred has noise var scale^2 var_pred, so in relative terms
            # sqrt(mse - var_R) / mean R is the merge's own relative noise, to set against
            # sqrt(var_pred) / mean pred (both unaffected by the bias that was removed).
            measured = np.sqrt(max(mse - s.vr.sum() / s.n.sum(), 0)) / meanR
            predicted = np.sqrt(s.vp.sum() / s.n.sum()) / meanP
            return 100 * (1 / scale - 1), 100 * measured, 100 * predicted, measured / predicted

        bias, meas, predp, ratio = stats(g)
        boot = np.array([stats(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(n_boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        rows.append(dict(band=b, n=int(m.sum()), n_tiles=len(g), mean_dn=float(g.r.sum() / g.n.sum()),
                         bias_pct=bias, bias_lo=lo[0], bias_hi=hi[0], measured_pct=meas, measured_lo=lo[1],
                         measured_hi=hi[1], predicted_pct=predp,
                         reference_pct=100 * np.sqrt(g.vr.sum() / g.n.sum()) / (g.r.sum() / g.n.sum()),
                         ratio=ratio, ratio_lo=lo[3], ratio_hi=hi[3]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- speed

def cpu_model():
    """Best available CPU name: sysctl on macOS, /proc/cpuinfo on Linux, platform.processor() otherwise.

    From Project 2 (my_library/onnx_export.py, _cpu_model), without its onnxruntime import.
    """
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip() or platform.processor()
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def machine_description():
    """What a timing belongs to: CPU, logical cores, OS, machine, Python, NumPy and OpenCV versions."""
    return {"cpu": cpu_model(), "logical_cores": os.cpu_count(), "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__,
            "opencv": cv2.__version__}


def time_pipeline(stages, repeats=3, clock=time.perf_counter):
    """Wall time of each stage of a pipeline over repeated runs, the first run discarded.

    Each run calls every stage in order with one shared dict (a stage reads what earlier stages
    put there). The first run is a warm-up (file cache, memory allocation, imports, OpenCV's
    thread pool) and is not counted; the next `repeats` are. Per stage and for the total:
    mean, sample sd (ddof = 1; 0 for one repeat), min and max, in seconds, and each stage's share
    of the mean total.

    Parameters
    ----------
    stages : list of (name, callable(ctx: dict) -> None).
    repeats : counted runs, >= 1.

    Returns
    -------
    (summary DataFrame: stage, mean_s, sd_s, min_s, max_s, share; the last row is "total"),
    (raw DataFrame: run, stage, seconds, counted).
    """
    rows = []
    for run in range(repeats + 1):
        ctx = {}
        for name, fn in stages:
            t0 = clock()
            fn(ctx)
            rows.append(dict(run=run, stage=name, seconds=clock() - t0, counted=run > 0))
    raw = pd.DataFrame(rows)
    kept = raw[raw["counted"]]
    per_run = kept.groupby("run")["seconds"].sum()
    out = []
    for name, _ in stages:
        x = kept.loc[kept["stage"] == name, "seconds"]
        out.append(dict(stage=name, mean_s=x.mean(), sd_s=x.std(ddof=1) if len(x) > 1 else 0.0,
                        min_s=x.min(), max_s=x.max()))
    out.append(dict(stage="total", mean_s=per_run.mean(), sd_s=per_run.std(ddof=1) if len(per_run) > 1 else 0.0,
                    min_s=per_run.min(), max_s=per_run.max()))
    summary = pd.DataFrame(out)
    summary["share"] = summary["mean_s"] / per_run.mean()
    return summary, raw


# ---------------------------------------------------------------------------- comparison and failures

def detail_kept_ci(Y_scene, Y_display, bands, sigma=4.0, tile=64, n_boot=500, seed=0, eps=1e-6):
    """detail_kept with a 95% interval from resampling tile x tile blocks (neighbors are not independent).

    Per band, the sums of d_display^2 and d_scene^2 over each tile are resampled with replacement
    and kept = sqrt(sum d_display^2 / sum d_scene^2) recomputed (percentile interval).

    Returns
    -------
    DataFrame: band, n, kept, lo, hi (one row per band with pixels).
    """
    rng = np.random.default_rng(seed)
    ls = np.log(np.maximum(np.asarray(Y_scene, np.float32), eps))
    ld = np.log(np.maximum(np.asarray(Y_display, np.float32), eps))
    ds2 = (ls - cv2.GaussianBlur(ls, (0, 0), sigma)) ** 2
    dd2 = (ld - cv2.GaussianBlur(ld, (0, 0), sigma)) ** 2
    h, w = ls.shape
    tiles = (np.arange(h)[:, None] // tile) * ((w + tile - 1) // tile) + np.arange(w)[None, :] // tile
    rows = []
    for b in range(int(bands.max()) + 1):
        m = bands == b
        if not m.any():
            continue
        g = pd.DataFrame(dict(t=tiles[m], s=ds2[m], d=dd2[m])).groupby("t").sum()
        S, D = g["s"].to_numpy(), g["d"].to_numpy()
        kept = np.sqrt(D.sum() / S.sum())
        idx = rng.integers(0, len(g), (n_boot, len(g)))
        boot = np.sqrt(D[idx].sum(axis=1) / np.maximum(S[idx].sum(axis=1), 1e-30))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(band=b, n=int(m.sum()), kept=float(kept), lo=float(lo), hi=float(hi)))
    return pd.DataFrame(rows)


def window_scores(score, size, stride=None):
    """Mean of `score` over every size = (h, w) window on a grid (stride default h / 4, w / 4).

    After Prof. James McNames' window choices in notebook A: part 6's zoom (a box filter of a score
    map, then its largest value) and part 7's busiest (a grid of boxes).

    Returns
    -------
    (means (ny, nx), row0s (ny,), col0s (nx,)): the window at [i, j] starts at (row0s[i], col0s[j]).
    """
    hh, ww = size
    H, W = score.shape
    sy, sx = stride or (max(1, hh // 4), max(1, ww // 4))
    r0 = np.arange(0, max(1, H - hh + 1), sy)
    c0 = np.arange(0, max(1, W - ww + 1), sx)
    box = cv2.boxFilter(np.asarray(score, np.float32), -1, (ww, hh), normalize=True,
                        borderType=cv2.BORDER_REPLICATE)
    centers = box[np.minimum(r0 + hh // 2, H - 1)][:, np.minimum(c0 + ww // 2, W - 1)]
    return centers, r0, c0


def pick_window(score, size, exclude=(), valid=None):
    """The size = (h, w) window with the largest mean score, not overlapping any `exclude` window.

    After Prof. James McNames' busiest (notebook A, part 7): the box mostly inside a valid region
    with the largest score.

    valid : optional bool map; a window counts only if at least 90% of it is valid.
    Returns (row, col, h, w), or None if no window qualifies.
    """
    hh, ww = size
    means, r0, c0 = window_scores(score, size)
    if valid is not None:
        vm, _, _ = window_scores(valid.astype(np.float32), size)
        means = np.where(vm >= 0.9, means, -np.inf)
    for (er, ec, eh, ew) in exclude:
        overlap = ((r0[:, None] < er + eh) & (r0[:, None] + hh > er) & (c0[None, :] < ec + ew) & (c0[None, :] + ww > ec))
        means = np.where(overlap, -np.inf, means)
    if not np.isfinite(means).any():
        return None
    i, j = np.unravel_index(int(np.argmax(means)), means.shape)
    return int(r0[i]), int(c0[j]), int(hh), int(ww)
