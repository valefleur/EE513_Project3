"""Bracketed-exposure HDR: loading a bracket, finding where it clips, and summarizing each frame.

A bracket is N raw frames of one static scene at one ISO, with the shutter time varied. Raw values
are proportional to light (verified for this camera in Part 0, linearity_test.py), so after the
black level is removed, frame j at pixel i holds z_ij ≈ E_i Δt_j, with E_i the light reaching the
pixel. A frame is useful at a pixel only where it is neither clipped (z at the sensor ceiling) nor
dim (z buried in read noise); the merge (later items) combines the frames that are.

Symbols follow Prof. James McNames' Lecture 14 slides and 14_computational_photography_a.ipynb:
E is light in electrons per second, Δt_j the exposure time, z_ij the raw value.

Attribution: clip_level and the clipped / dim marking are adapted from Professor James McNames'
14_computational_photography_a.ipynb (EE 513, Portland State University, Fall 2026), functions
clip_level and marked, extended here to the four Bayer planes and to per-frame reporting.
Written with help from Claude Opus 5.5 (Anthropic).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import my_library.burst as bu
import my_library.image_metadata as meta

CLIP_MIN_FRACTION = 1e-3   # notebook A: a plateau holding under 0.1% of the pixels is not clipping
CLIP_MARGIN_DN = 8         # notebook A: within 8 DN of the clip level counts as clipped
DIM_ELECTRONS = 10.0       # notebook A: under 10 e- per pixel the SNR is under about 2 (shot + read)


def load_bracket(paths):
    """Read a bracket of raw files as Bayer planes in DN, sorted from shortest to longest exposure.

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
    with np.errstate(all="ignore"):
        med = np.nanmedian(per_frame, axis=0) if np.isfinite(per_frame).any() else np.full(4, np.nan)
    return per_frame, np.where(np.isfinite(med), med, float(white_level))


def clipped_mask(frame_planes, levels, margin=CLIP_MARGIN_DN):
    """Pixels (2 x 2 Bayer blocks) where any of the four planes is within `margin` of its clip level.

    One clipped plane is enough: its color is wrong there, so the merge must not use that frame
    at that block (notebook A marks a block by the largest of its four values).

    Parameters
    ----------
    frame_planes : (4, h, w) raw DN.  levels : (4,) clip level per plane, DN.  margin : DN.

    Returns
    -------
    bool array (h, w).
    """
    lv = np.asarray(levels, float).reshape(4, 1, 1)
    return np.any(np.asarray(frame_planes, float) >= lv - margin, axis=0)


def electrons_per_pixel(frame_planes, black, K):
    """Mean signal per pixel of each 2 x 2 block, in electrons: mean_c (DN_c - black_c) / K.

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
    """Unclipped blocks with under `threshold_e` electrons per pixel (notebook A's blue pixels).

    At 10 e- with about 2.9 e- read noise (ISO 200, Project 2 PTC), SNR = 10 / sqrt(10 + 2.9^2)
    ≈ 2.4, so these blocks add little to the merge.

    Returns
    -------
    bool array (h, w).
    """
    return (electrons_per_pixel(frame_planes, black, K) < threshold_e) & ~clipped


def conversion_gain(cal, iso, path, black, white):
    """Conversion gain K (DN per electron) for an ISO, and where it came from.

    Measured first: the photon transfer row for exactly this ISO in calibration/noise_model.csv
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


def bracket_summary(planes, frames, levels, black, K):
    """One row per frame: exposure, stops below the longest, fractions clipped and dim, median signal.

    Parameters
    ----------
    planes : (N, 4, h, w) raw DN, sorted by exposure.  frames : DataFrame from load_bracket.
    levels : (4,) clip level per plane, DN.  black : (4,) DN.  K : DN per electron.

    Returns
    -------
    DataFrame with columns file, exposure_s, stops (log2 of Δt over the longest Δt, so 0 for the
    longest and negative below it), iso, clipped_pct, dim_pct, median_e (electrons per pixel).
    """
    rows = []
    t_max = frames["exposure_s"].max()
    for f, (_, meta_row) in zip(planes, frames.iterrows()):
        clip = clipped_mask(f, levels)
        e = electrons_per_pixel(f, black, K)
        dim = (e < DIM_ELECTRONS) & ~clip
        rows.append(dict(file=meta_row["file"], exposure_s=meta_row["exposure_s"],
                         stops=float(np.log2(meta_row["exposure_s"] / t_max)), iso=meta_row["iso"],
                         clipped_pct=100.0 * clip.mean(), dim_pct=100.0 * dim.mean(),
                         median_e=float(np.median(e))))
    return pd.DataFrame(rows)
