"""calibration.py -- the camera constants the Part A pipeline needs, measured once and committed.

Everything is measured per Bayer channel on the RGGB-aligned planes of the full frame
(burst.mosaic_to_rggb_planes: plane pixel (i, j) is the 2 x 2 tile whose red site is at mosaic
row dr + 2i, column dc + 2j). Positions in every table and map below use that grid, so a crop
only needs its plane origin to find its part.

    dark frames  -> black level and read noise per channel, hot / stuck-high pixels
    flat fields  -> lens shading per channel, dead / stuck-low pixels, photon transfer curve
    P1 charts    -> white balance gains and color matrix per lighting type

The raw captures are not in the repository; the products are (calibration/), so the default
sample run works anywhere. project2.py --data full --calibrate rebuilds them.

Methods follow Project 1 (my_library.noise_measurement, my_library.shading, my_library.
color_measurement). The defect-pixel and per-channel shading requirements are Prof. James
McNames' (Project 2 assignment, Part A: "Find your camera's hot and stuck pixels from a dark
frame rather than assuming it has none"; shading "applied per Bayer channel rather than as one
gray correction"). Written with help from Claude (Anthropic).
"""
import contextlib
import io
import json
from pathlib import Path

import colour
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

import my_library.burst as bu
import my_library.image_metadata as meta
import my_library.noise_measurement as nm
import my_library.white_balance as wb

CAL_DIR = Path("calibration")
WB_TABLE = CAL_DIR / "p1_white_balance_gains.csv"        # HW4 deliverable 05a, one row per chart
COLOR_MATRICES = Path("misc/color_matrices.json")        # Project 1 color step, per-chart matrices
SHADING_FACTOR = 8                                       # stored shading map: 1/8 of plane resolution

# Lighting labels used in misc/detector_scenes.csv -> the Project 1 chart rounds measured under it.
LIGHTING_ROUNDS = {"florescent": ["florescent"], "led": ["led"], "incandesent": ["incandesent"],
                   "cloudy": ["cloudy1", "cloudy2"], "shade": ["shade"]}
HOT_SIGMA = 6.0          # statistically elevated: dark mean above the channel median by 6 robust sd
HOT_VISIBLE = 5.0        # ... AND above it by 5 x the channel's single-frame read noise (visible in one frame)
CORRECTED_KINDS = ("hot", "stuck", "dead", "bright")     # "warm" pixels are recorded, never corrected
FLAT_DEFECT_FRACTION = 0.5   # dead if below 50% (bright if above 150%) of its 5x5 neighborhood


# ---------------------------------------------------------------------------
# Dark frames: black level, read noise, hot pixels
# ---------------------------------------------------------------------------

def dark_frame_statistics(paths):
    """Per-pixel temporal mean and variance of a dark-frame series, in DN, one pass.

    Math: with N frames x_k(p), mean(p) = (1/N) sum x_k and the unbiased variance
    var(p) = (sum x_k^2 - N mean^2) / (N - 1), accumulated in float64 so the subtraction of two
    large sums keeps its precision (12-bit data, N ~ 12).

    Parameters
    ----------
    paths : list of raw files, one ISO and exposure (lens-capped).

    Also records each frame's spatial mean per channel, frame_means[k, c]: the black level's
    uncertainty comes from how those vary between frames (black_and_read_noise). A second pass
    records each frame's share of the temporal variance per channel,
        v_k(c) = mean over pixels of (x_k(p) - mean(p))^2,
    whose average times N / (N - 1) is the read noise squared; their spread between frames
    gives the read noise's uncertainty. Pixels with a temporal variance above 16 x the channel
    median (hot and RTS pixels) are left out of v_k, so a few defects can't set the spread.

    Returns
    -------
    dict with mean, var (float32, (4, h, w), RGGB planes), frame_means (float64, (N, 4)),
    frame_vars (float64, (N, 4)), n, iso, exposure_s.
    """
    s = s2 = None
    frame_means = []
    for p in paths:
        planes = bu.load_rggb_planes_dn(p)[0].astype(np.float64)
        if s is None:
            s, s2 = np.zeros_like(planes), np.zeros_like(planes)
        s += planes
        s2 += planes ** 2
        frame_means.append(planes.mean(axis=(1, 2)))
    n = len(paths)
    if n < 2:
        raise ValueError("need at least two dark frames")
    mean = s / n
    var = (s2 - n * mean ** 2) / (n - 1)
    quiet = var <= 16 * np.median(var.reshape(4, -1), axis=1)[:, None, None]
    frame_vars = []
    for p in paths:
        d2 = (bu.load_rggb_planes_dn(p)[0].astype(np.float64) - mean) ** 2
        frame_vars.append([float(d2[c][quiet[c]].mean()) for c in range(4)])
    md = meta.raw_metadata(paths[0])
    return {"mean": mean.astype(np.float32), "var": np.maximum(var, 0).astype(np.float32),
            "frame_means": np.asarray(frame_means), "frame_vars": np.asarray(frame_vars), "n": n,
            "iso": int(md.iso), "exposure_s": float(md.exposure_s)}


def robust_sd(x):
    """1.4826 * median absolute deviation: the Gaussian sd, unmoved by a few outliers."""
    x = np.asarray(x, float).ravel()
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def hot_pixels(stats, k=HOT_SIGMA, visible=HOT_VISIBLE):
    """Hot, stuck-high and warm pixels: dark mean above the rest of its channel.

    Two tests, per channel c, on m(p), the pixel's mean over the N dark frames:
      statistical  m(p) - median(m) > k * s_c, with s_c = 1.4826 MAD(m) (k = 6: about one false
                   alarm per 10^9 Gaussian pixels). s_c is the spread of an N-frame MEAN, so it
                   is small (0.5 DN at ISO 64 for N = 12) and 6 s_c can be below the noise of a
                   single photograph.
      visible      m(p) - median(m) > visible * r_c, with r_c the channel's typical single-frame
                   temporal sd (sqrt of the median per-pixel variance), i.e. the excess would
                   stand out at 5 sd in ONE frame, which is when correcting it helps an image.
    Both -> "hot" ("stuck" if it also barely varies in time: temporal sd below r_c / 4).
    Statistical only -> "warm": real (far more of them than Gaussian noise predicts, and many
    repeat across ISOs) but invisible in a single frame, so recorded and never corrected.
    On this camera's first calibration the statistical test alone flagged 5660 pixels at ISO
    2000 and 805 at ISO 64, none more than 26 DN above black; with both tests, 108 and 0.

    Returns
    -------
    pandas.DataFrame: plane (0..3 = R, G1, G2, B), row, col (plane pixels), kind (hot, stuck,
    warm), excess_dn (above the channel median), z (excess / s_c), z_frame (excess / r_c), iso.
    """
    rows = []
    for c in range(4):
        m, v = stats["mean"][c], stats["var"][c]
        med, s = float(np.median(m)), max(robust_sd(m), 1e-6)
        r = max(float(np.sqrt(np.median(v))), 1e-6)
        for i, j in zip(*np.nonzero(m - med > k * s)):
            excess = float(m[i, j] - med)
            kind = "warm" if excess <= visible * r else ("stuck" if np.sqrt(v[i, j]) < 0.25 * r else "hot")
            rows.append({"plane": c, "row": int(i), "col": int(j), "kind": kind, "excess_dn": excess,
                         "z": excess / s, "z_frame": excess / r, "iso": stats["iso"]})
    return pd.DataFrame(rows, columns=["plane", "row", "col", "kind", "excess_dn", "z", "z_frame", "iso"])


def black_and_read_noise(stats, defects=None):
    """Black level, read noise and dark fixed-pattern noise per channel, defects excluded.

    black_dn   MEAN over pixels of the per-pixel dark mean (dark current at 1/10 s is
               negligible next to 0.1 DN; Project 1 measured it). Not the median: integer DN
               averaged over N frames lie on a 1/N DN grid, so a median lands on that grid
               (527.417 / 527.500 / 527.583 for N = 12) and channel differences of one step
               are quantization, not measurement. Defects are excluded, so the mean is safe.
    black_se   standard error from the frames, sd_k(frame mean_k) / sqrt(N) (review R5). The
               pixels of one frame share any frame-wide offset, so they are not ~10^6
               independent samples; the frames are the independent repeats. A formula over
               pixels (1.2533 s / sqrt(n_pixels)) gave 0.0008 DN, far below the 1/N grid.
    read_dn    sqrt(mean over pixels of the temporal variance): the rms read noise of ONE frame
    read_se    its standard error from the frames: with v_k each frame's share of the variance
               (dark_frame_statistics), SE(read^2) = sd_k(v_k) / sqrt(N) x N / (N - 1), and
               SE(read) = SE(read^2) / (2 read). The v_k share the per-pixel mean, so they are
               slightly correlated; with N = 12 the effect on the SE is a few percent.
    fpn_dn     robust spread of the per-pixel means with the temporal part removed:
               sqrt(max(s^2 - read^2 / N, 0))

    Returns
    -------
    pandas.DataFrame, one row per channel (R, G1, G2, B), plus iso, n_frames, exposure_s.
    """
    ok = np.ones(stats["mean"].shape, bool)
    if defects is not None and len(defects):
        d = defects[defects["iso"] == stats["iso"]] if "iso" in defects else defects
        ok[d["plane"].to_numpy(), d["row"].to_numpy(), d["col"].to_numpy()] = False
    rows = []
    for c, name in enumerate(bu.RGGB_PLANES):
        m, v = stats["mean"][c][ok[c]], stats["var"][c][ok[c]]
        s, read = robust_sd(m), float(np.sqrt(v.mean()))
        n = stats["n"]
        fm = stats["frame_means"][:, c] if "frame_means" in stats else None
        black_se = float(np.std(fm, ddof=1) / np.sqrt(n)) if fm is not None else float("nan")
        fv = stats["frame_vars"][:, c] if "frame_vars" in stats else None
        read_se = float(np.std(fv, ddof=1) / np.sqrt(n) * n / (n - 1) / (2 * read)) \
            if fv is not None and read > 0 else float("nan")
        rows.append({"iso": stats["iso"], "channel": name, "black_dn": float(np.mean(m)),
                     "black_se_dn": black_se, "read_dn": read, "read_se_dn": read_se,
                     "fpn_dn": float(np.sqrt(max(s ** 2 - read ** 2 / n, 0.0))),
                     "n_frames": n, "exposure_s": stats["exposure_s"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Flat fields: lens shading per channel, dead pixels
# ---------------------------------------------------------------------------

def flat_field_mean(paths, black_level, saturation, low=0.15, high=0.85):
    """Average of the well-exposed flat-field frames, each normalized per channel to its center.

    Each frame is read as raw DN planes and converted per channel,
    x_c = (DN_c - black_c) / (saturation - black_c), so a per-channel black level (4 values,
    from the dark frames) lands on its own channel. (Passing it to bu.load_rggb_planes, which
    subtracts one black level from the whole mosaic before splitting it, broadcast the mosaic
    into four copies; mosaic_to_rggb_planes now refuses a per-channel black level.)

    A frame is used if every channel's center mean lies in [low, high] of full scale and less
    than 0.1% of its pixels are clipped, so neither noise nor saturation shapes the map. Each
    channel is divided by its own central 10% mean before averaging, so frames of different
    exposure (the PTC series) contribute equally.

    Parameters
    ----------
    paths : list of raw files.
    black_level : float or 4 values (R, G1, G2, B), DN.
    saturation : float, DN.

    Returns
    -------
    (planes, used) : float32 (4, h, w) mean normalized flat; list of file names used.
    """
    b = np.broadcast_to(np.asarray(black_level, float).reshape(-1), (4,)).reshape(4, 1, 1)
    acc, used = None, []
    for p in paths:
        dn = bu.load_rggb_planes_dn(p)[0].astype(np.float32)
        x = (dn - b) / (saturation - b)
        if x.ndim != 3 or x.shape[0] != 4:
            raise ValueError(f"{Path(p).name}: expected (4, h, w) planes, got {x.shape}")
        centers = np.asarray(center_mean(x))
        if not (np.all(centers >= low) and np.all(centers <= high) and np.mean(x >= 0.999) < 1e-3):
            continue
        x = x / centers[:, None, None]
        acc = x.astype(np.float64) if acc is None else acc + x
        used.append(Path(p).name)
    if acc is None:
        raise ValueError(f"no flat field between {low:.0%} and {high:.0%} of full scale")
    return (acc / len(used)).astype(np.float32), used


def center_mean(img, frac=0.10):
    """Mean of the central frac x frac region of the last two axes (Project 1 shading.center_mean).

    Parameters
    ----------
    img : array (h, w), or (..., h, w) such as (4, h, w) planes.
    frac : float, side of the central region as a fraction of each dimension.

    Returns
    -------
    float for a 2-D input; otherwise an array of shape img.shape[:-2], one mean per leading index.
    """
    img = np.asarray(img)
    if img.ndim < 2:
        raise ValueError(f"center_mean needs at least 2 dimensions, got shape {img.shape}")
    h, w = img.shape[-2:]
    dh, dw = max(1, int(h * frac / 2)), max(1, int(w * frac / 2))
    m = img[..., h // 2 - dh:h // 2 + dh, w // 2 - dw:w // 2 + dw].mean(axis=(-2, -1))
    return float(m) if img.ndim == 2 else m


def shading_maps(flat, factor=SHADING_FACTOR, smooth_sigma=1.0):
    """Relative illumination per channel at 1/factor resolution, 1.0 at the center.

    Math: S_c(p) = smooth(flat_c)(p) / center_mean(flat_c). Block means over factor x factor
    plane pixels then a small Gaussian remove pixel noise and PRNU, which belong to the sensor,
    not the lens. Normalizing each channel to its own center leaves the center's color to white
    balance and corrects only the color shift toward the corners (color shading).
    Correction: x_c / S_c(p) (isp.correct_shading), after upsampling with expand_shading.

    Returns
    -------
    float32 (4, h // factor, w // factor).
    """
    c, h, w = flat.shape
    hh, ww = h // factor, w // factor
    if hh < 1 or ww < 1:
        raise ValueError(f"flat field planes {h} x {w} are smaller than one {factor} x {factor} shading block")
    blocks = flat[:, :hh * factor, :ww * factor].reshape(c, hh, factor, ww, factor).mean(axis=(2, 4))
    if smooth_sigma:
        blocks = np.stack([cv2.GaussianBlur(b, (0, 0), smooth_sigma) for b in blocks])
    return (blocks / center_mean(blocks)[:, None, None]).astype(np.float32)


def expand_shading(maps, full_shape, origin=(0, 0), shape=None):
    """Upsample the stored maps to plane resolution and cut out a region.

    Parameters
    ----------
    maps : (4, h', w') from shading_maps.
    full_shape : (h, w) plane shape of the full frame the maps were measured on.
    origin : (row, col) plane pixel of the region's top-left corner.
    shape : (rows, cols) of the region; default the rest of the frame.

    Returns
    -------
    float32 (4, rows, cols); bilinear interpolation (cv2.resize, pixel centers aligned).
    """
    full = np.stack([cv2.resize(m, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_LINEAR) for m in maps])
    r0, c0 = origin
    rows, cols = shape if shape is not None else (full_shape[0] - r0, full_shape[1] - c0)
    return full[:, r0:r0 + rows, c0:c0 + cols]


def flat_defects(flat, frac=FLAT_DEFECT_FRACTION, size=5):
    """Dead (stuck-low) and bright pixels in a normalized flat field.

    A pixel is flagged when its value differs from the median of its size x size same-color
    neighborhood by more than frac of that median: below (1 - frac) "dead", above (1 + frac)
    "bright". Smooth shading cancels in the ratio, so only single-pixel defects remain.

    Returns
    -------
    pandas.DataFrame: plane, row, col, kind, ratio.
    """
    rows = []
    for c in range(flat.shape[0]):
        ratio = flat[c] / np.maximum(median_filter(flat[c], size=size, mode="nearest"), 1e-6)
        for kind, mask in (("dead", ratio < 1 - frac), ("bright", ratio > 1 + frac)):
            for i, j in zip(*np.nonzero(mask)):
                rows.append({"plane": c, "row": int(i), "col": int(j), "kind": kind, "ratio": float(ratio[i, j])})
    return pd.DataFrame(rows, columns=["plane", "row", "col", "kind", "ratio"])


def photon_transfer(folder, saturation, black_level):
    """Project 1's photon transfer fit (noise_measurement.measure_ptc) on new flat-field pairs.

    var(S) = K S + c over the consecutive pairs below 10% of the span; returns a one-row
    DataFrame: iso, K_dn_per_e, K_sd, read_e, read_sd_e, c_dn2, black_dn, n_pairs, method.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        r = nm.measure_ptc(folder, saturation, black_level)
    f = r["fit"]
    return pd.DataFrame([{"source": "flat-field pairs (photon transfer)", "iso": int(r["iso"]),
                          "K_dn_per_e": f["K"], "K_sd": f["sK"], "read_e": f["read"], "read_sd_e": f["s_read"],
                          "c_dn2": f["c"], "black_dn": black_level, "n_pairs": int(r["n_used"]),
                          "method": r["method"]}])


# ---------------------------------------------------------------------------
# White balance gains and color matrix per lighting type (Project 1)
# ---------------------------------------------------------------------------

def white_balance_gains(lighting, table=WB_TABLE):
    """Gains (R, G, B) for a lighting label: mean over every chart of its P1 rounds, with sd.

    Gains are normalized to G = 1 (white_balance.gains_from_gray), so the balanced green keeps
    its scale and red and blue are raised to match it.

    Returns
    -------
    (gains, sd, n_charts) : arrays of 3, 3 and an int.
    """
    df = pd.read_csv(table)
    rows = df[df["round"].isin(LIGHTING_ROUNDS[lighting])]
    if rows.empty:
        raise ValueError(f"no white balance gains for lighting {lighting!r}")
    g = rows[["gR", "gG", "gB"]]
    return g.mean().to_numpy(), g.std(ddof=1).fillna(0).to_numpy(), len(rows)


def color_matrix(lighting, path=COLOR_MATRICES):
    """Camera RGB (balanced) -> XYZ matrix for a lighting label: mean of the per-chart matrices.

    Project 1 fitted one matrix per chart (XYZ = M rgb, reference XYZ of the ColorChecker,
    D50). The mean over every chart of the label's rounds is used, and the element-wise sd
    across charts is its uncertainty (cloudy1 and cloudy2 pooled differ by up to 0.09).

    Returns
    -------
    (M, sd, n_charts) : 3 x 3, 3 x 3, int.
    """
    data = json.loads(Path(path).read_text())
    mats = [np.asarray(m, float) for rnd in LIGHTING_ROUNDS[lighting] for m in data[rnd]["per_chart"].values()]
    if not mats:
        raise ValueError(f"no color matrices for lighting {lighting!r}")
    stack = np.stack(mats)
    return stack.mean(0), stack.std(0, ddof=1) if len(mats) > 1 else np.zeros((3, 3)), len(mats)


def camera_to_srgb(M_xyz):
    """Camera RGB -> linear sRGB (D65): A = T M, with T = Bradford(D50 -> D65) then XYZ -> sRGB.

    The ColorChecker reference XYZ, and so M, is relative to the chart data's illuminant (D50).
    T is the same transform white_balance._xyz_d50_to_srgb8 applies (colour-science, Bradford),
    evaluated on the identity to get it as a matrix: f(x) = x @ F, so T = F^T.

    Returns
    -------
    3 x 3 array A with linear_srgb = A @ rgb.
    """
    _, _, illuminant = wb.load_reference()
    F = colour.XYZ_to_sRGB(np.eye(3), illuminant=illuminant, chromatic_adaptation_transform="Bradford",
                           apply_cctf_encoding=False)
    return np.asarray(F).T @ np.asarray(M_xyz, float)


# ---------------------------------------------------------------------------
# Save and load the committed products
# ---------------------------------------------------------------------------

def save_shading(maps, info, cal_dir=None):
    """calibration/shading_rggb.npy (float32, 1/8 resolution) + shading_rggb.json (where from).

    cal_dir defaults to the module's CAL_DIR at call time (not import time), so it can be redirected.
    """
    cal_dir = Path(cal_dir if cal_dir is not None else CAL_DIR)
    cal_dir.mkdir(parents=True, exist_ok=True)
    np.save(cal_dir / "shading_rggb.npy", maps.astype(np.float32))
    (cal_dir / "shading_rggb.json").write_text(json.dumps(info, indent=2) + "\n")


def load_calibration(cal_dir=None):
    """Everything calibration/ holds, as a dict; keys are absent for products not measured yet.

    Keys: shading (maps), shading_info, defects (DataFrame), dark (DataFrame, per ISO and
    channel), noise (DataFrame, PTC rows).
    """
    cal_dir, out = Path(cal_dir if cal_dir is not None else CAL_DIR), {}
    if (cal_dir / "shading_rggb.npy").exists():
        out["shading"] = np.load(cal_dir / "shading_rggb.npy")
        out["shading_info"] = json.loads((cal_dir / "shading_rggb.json").read_text())
    for key, name in (("defects", "defect_pixels.csv"), ("dark", "dark_frames.csv"), ("noise", "noise_model.csv")):
        if (cal_dir / name).exists():
            out[key] = pd.read_csv(cal_dir / name)
    return out


def black_levels(cal, iso, default):
    """Per-channel black level (R, G1, G2, B) in DN for an ISO: the measured dark frames at the
    nearest ISO, or `default` for all four if no dark frames were measured."""
    dark = cal.get("dark")
    if dark is None or dark.empty:
        return np.full(4, float(default)), "default (Project 1)"
    nearest = dark["iso"].iloc[(dark["iso"] - iso).abs().argmin()]
    d = dark[dark["iso"] == nearest].set_index("channel").loc[list(bu.RGGB_PLANES)]
    return d["black_dn"].to_numpy(float), f"dark frames, ISO {nearest}"


def read_noise_floor(cal, iso, span):
    """The noise model's intercept b for an ISO, from the dark frames taken AT that ISO.

    var(x) = a x + b in linear units (x = (DN - black) / span), so the read-noise floor is
    b = read_DN^2 / span^2 with read_DN the rms over the four channels of the dark frames'
    temporal sd: read_rms^2 = mean_c(read_c^2). Uncertainty: SE(b) = 2 read_rms SE(read_rms) /
    span^2, with SE(read_rms) = sqrt(sum_c (read_c SE_c)^2) / (4 read_rms) (first order).

    No nearest-ISO substitute: read noise changes with analog gain (1.85 DN at ISO 64, 3.6 at
    2000), so a dark series at another ISO would be the wrong number. None when this ISO has no
    dark frames.

    Returns
    -------
    dict with b, b_sd, read_dn, read_se_dn, n_frames, source; or None.
    """
    dark = cal.get("dark")
    if dark is None or dark.empty or "read_dn" not in dark or not (dark["iso"] == iso).any():
        return None
    d = dark[dark["iso"] == iso]
    r = d["read_dn"].to_numpy(float)
    se = d["read_se_dn"].to_numpy(float) if "read_se_dn" in d else np.full(len(r), np.nan)
    rms = float(np.sqrt(np.mean(r ** 2)))
    rms_se = float(np.sqrt(np.sum((r * se) ** 2)) / (len(r) * rms))
    return {"b": rms ** 2 / span ** 2, "b_sd": 2 * rms * rms_se / span ** 2 if np.isfinite(rms_se) else 0.0,
            "read_dn": rms, "read_se_dn": rms_se, "n_frames": int(d["n_frames"].iloc[0]),
            "source": f"dark frames, ISO {iso}"}


def local_defects(cal, origin, shape, iso=None):
    """Defects to correct inside a region, in the region's own plane coordinates.

    Only CORRECTED_KINDS (warm pixels are not defects). Dark-frame defects come from the dark
    ISO nearest to `iso` (hot pixels grow with gain, so another ISO's list is the wrong one);
    flat-field defects (dead, bright) apply at every ISO. iso=None keeps every ISO's list.

    Returns
    -------
    pandas.DataFrame with plane, row, col (may be empty).
    """
    d = cal.get("defects")
    if d is None or d.empty:
        return pd.DataFrame(columns=["plane", "row", "col"])
    d = d[d["kind"].isin(CORRECTED_KINDS)]
    if iso is not None and "iso" in d and d["iso"].notna().any():
        dark_isos = d["iso"].dropna().unique()
        nearest = dark_isos[np.abs(dark_isos - iso).argmin()]
        d = d[d["iso"].isna() | (d["iso"] == nearest)]
    r0, c0 = origin
    inside = (d["row"] >= r0) & (d["row"] < r0 + shape[0]) & (d["col"] >= c0) & (d["col"] < c0 + shape[1])
    out = d.loc[inside, ["plane", "row", "col"]].drop_duplicates().copy()
    out["row"] -= r0
    out["col"] -= c0
    return out.reset_index(drop=True)
