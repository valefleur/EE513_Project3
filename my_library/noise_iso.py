"""noise_iso.py -- does the conversion gain follow ISO, and is the raw noise white? (Review R1)

The leave-one-out noise model (burst.noise_model_from_burst) gave K = 2.18 DN/e- at ISO 2000,
where Project 1's ISO 64 value scaled by ISO predicts 7.91. Two explanations predict different
things, and the two tests here separate them:

  1. Spatially filtered raw (noise reduction or sharpening before the DNG is written). The
     per-pixel variance is then not the sensor's: a filter h scales white noise power by
     sum(h^2), so K comes out low (smoothing) or high (sharpening). Test: the correlation of
     the scene-free difference d = frame 0 - mean of the other frames between neighbors
     (0 for true raw), and K refitted from k x k block means (aggregated variance).
  2. ISO that is not analog gain (gain ceiling, digital or metadata gain, dual conversion
     gain). Then K is the sensor's true value and simply stops scaling with ISO. Test: K
     against ISO over every still-life burst, next to the camera's own DNG NoiseProfile.

Aggregated variance, the math. With independent noise of variance v(p) = a x(p) + b per pixel
(one a, b for every color, pre-white-balance linear units), the mean of a k x k block of d has
    var = (1/k^4) sum_p v(p) = (a xbar + b) / k^2,
so k^2 var(block mean) is linear in the block's mean signal with the SAME a and b, whatever
mix of colors the block holds. If instead the raw noise is n = h * w (w white), then
    k^2 var(block mean) = sigma_w^2 sum_D c(D) (1 - |D_r|/k)(1 - |D_c|/k),
with c the autocorrelation of h; as k grows this tends to sigma_w^2 (sum h)^2, the noise power
at zero frequency, which a filter that preserves flat regions (sum h = 1) leaves untouched. So
K from blocks (K_k) converges to the sensor's K while K from pixels (K_1) is off by sum(h^2).
White noise: K_1 = K_2 = ... = K_16. Filtered: K_k drifts with k and levels off. The approach is
slow for a wide filter: for a 3 x 3 binomial (sum h^2 = 0.14) K_k / K = 0.14, 0.39, 0.66, 0.82
and 0.91 at k = 1, 2, 4, 8, 16, so the largest block is a lower bound when K_k still rises.

Caveat: the n - 1 other frames are aligned by sub-pixel bilinear warps, which smooth THEIR
noise (burst.undo_shift). That part carries 1/n of var(d), so K_1 can read low by up to ~1/n
(5% for n = 20 at a half-pixel shift; ~1% at the 0.06 px shifts measured); block means are
unaffected, because a warp preserves the zero-frequency power.

Built on burst.noise_model_from_burst (leave-one-out fit) and image_metadata.read_tiff_tags /
noise_profile (Project 1). Written with help from Claude (Anthropic).
"""
import numpy as np
import pandas as pd

import my_library.burst as bu
import my_library.image_metadata as meta

TAG_BASELINE_EXPOSURE = 50730     # DNG BaselineExposure, EV (signed rational)
BLOCKS = (1, 2, 4, 8, 16)         # block sides, in mosaic pixels
# Mosaic lags (row, col) for the neighbor correlation: nearest neighbors are another color,
# lag 2 is the same color (one plane pixel).
LAGS = ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0))
MIN_BLOCKS = 3000                 # fewest blocks for a K_k worth quoting (~20 bins of 150)


def block_means(img, k):
    """Mean over non-overlapping k x k blocks (the edge remainder is dropped).

    Parameters
    ----------
    img : 2-D array. k : int >= 1.

    Returns
    -------
    float64 array (H // k, W // k).
    """
    a = np.asarray(img, np.float64)
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def lag_correlation(d, lag, clip_sigma=5.0):
    """Correlation coefficient of d with itself shifted by `lag` = (rows, cols) >= 0.

    rho = sum(u v) / sqrt(sum(u^2) sum(v^2)) over pixel pairs (p, p + lag), with u, v the
    pair's values minus the median of d. Pairs where either value lies beyond clip_sigma
    robust sd (1.4826 MAD) are dropped, so edges the alignment didn't cancel can't dominate.
    For independent noise rho = 0 with standard error about 1 / sqrt(pairs).

    Returns
    -------
    (rho, standard error, number of pairs)
    """
    d = np.asarray(d, np.float64)
    dr, dc = lag
    u, v = d[:d.shape[0] - dr, :d.shape[1] - dc], d[dr:, dc:]
    med = np.median(d)
    s = 1.4826 * np.median(np.abs(d - med))
    ok = (np.abs(u - med) < clip_sigma * s) & (np.abs(v - med) < clip_sigma * s)
    u, v = u[ok] - med, v[ok] - med
    n = int(u.size)
    return float(np.sum(u * v) / np.sqrt(np.sum(u * u) * np.sum(v * v))), 1.0 / np.sqrt(n), n


def aggregated_noise_models(single_mosaic, loo_mosaic, n_frames, blocks=BLOCKS):
    """The leave-one-out noise model refitted from k x k block means, one fit per k.

    Block means of frame 0 and of the leave-one-out mean go through
    burst.noise_model_from_burst, and the fitted a, b are multiplied by k^2 (module
    docstring), so every row is in per-pixel units and white noise gives the same a at every
    k. Bins shrink with the block count (at least ~200 blocks per bin).

    Parameters
    ----------
    single_mosaic, loo_mosaic : 2-D RGGB mosaics, linear light (black 0, saturation 1).
    n_frames : int, frames in the burst (frame 0 + the n - 1 in loo_mosaic).
    blocks : block sides in mosaic pixels.

    Returns
    -------
    pandas.DataFrame: k, a, a_sd, b, b_sd, n_blocks.
    """
    rows = []
    for k in blocks:
        s1, sl = block_means(single_mosaic, k), block_means(loo_mosaic, k)
        n_bins = int(np.clip(s1.size // 200, 6, 24))
        fit = bu.noise_model_from_burst(s1, sl, n_frames, n_bins=n_bins)
        rows.append({"k": k, "a": fit["a"] * k * k, "a_sd": fit["a_sd"] * k * k,
                     "b": fit["b"] * k * k, "b_sd": fit["b_sd"] * k * k, "n_blocks": int(s1.size)})
    return pd.DataFrame(rows)


def noise_whiteness(single_planes, loo_planes, n_frames, span, blocks=BLOCKS, lags=LAGS, min_blocks=MIN_BLOCKS):
    """Both R1 diagnostics for one burst: neighbor correlations of d and K from block means.

    Parameters
    ----------
    single_planes, loo_planes : (4, h, w) RGGB planes, linear light: frame 0 (unwarped) and the
        mean of the other n - 1 aligned frames.
    n_frames : int.
    span : float, saturation - black in DN, so K = a * span (DN/e-).
    min_blocks : the reference block size k_ref is the largest k with at least this many blocks.

    Frame 0 is first divided by its brightness relative to the other frames (frame_gains).

    Returns
    -------
    dict with
        "rho" : {lag: (rho, se, pairs)} on the mosaic of d = frame 0 / g - leave-one-out mean
        "blocks" : DataFrame from aggregated_noise_models plus K, K_sd (DN/e-) and read_e
                   (sqrt(b) span / K, NaN when b <= 0)
        "gains" : (4,) frame 0 / the others, per plane
        "k_ref", "k_ratio" : the reference block size and K at it / K per pixel (1 for white
                   noise; > 1 smoothing, < 1 sharpening before the DNG)
    """
    single, loo = np.asarray(single_planes, np.float64), np.asarray(loo_planes, np.float64)
    gains = frame_gains(single, loo)
    s, l = bu.planes_to_mosaic(single / gains[:, None, None]), bu.planes_to_mosaic(loo)
    d = s - l
    rho = {lag: lag_correlation(d, lag) for lag in lags}
    t = aggregated_noise_models(s, l, n_frames, blocks)
    t["K"], t["K_sd"] = t["a"] * span, t["a_sd"] * span
    t["read_e"] = np.where(t["b"] > 0, np.sqrt(np.maximum(t["b"], 0)) * span / t["K"], np.nan)
    ok = t[t["n_blocks"] >= min_blocks]
    k_ref = int(ok["k"].iloc[-1]) if len(ok) else int(t["k"].iloc[0])
    K_ref = float(t.loc[t["k"] == k_ref, "K"].iloc[0])
    return {"rho": rho, "blocks": t, "gains": gains, "k_ref": k_ref, "k_ratio": K_ref / float(t["K"].iloc[0])}


def frame_gains(single_planes, loo_planes, low=0.05, high=0.9):
    """Brightness of frame 0 relative to the other frames, per plane: least squares through 0.

    g_c = sum(s l) / sum(l^2) over pixels with low < l < high. Outdoors under cloud the light
    drifts between frames (1.2-1.3% for frame 0 of the ISO 2000 sample), leaving (g - 1) x in
    d: a scene-shaped term that block means do not average away. The binned fit
    (burst.noise_model_from_burst) measures spread about each bin's median, so it removes the
    part that is constant within a bin and keeps only (g - 1) times the spread of signal inside
    the bin. That is small with 24 narrow bins but grows when few blocks force wide bins, so
    frame 0 is divided by g first (noise in s barely biases g: it is independent of l and
    averages over ~10^6 pixels).

    Returns
    -------
    float64 array (4,).
    """
    s, l = np.asarray(single_planes, np.float64), np.asarray(loo_planes, np.float64)
    g = []
    for c in range(s.shape[0]):
        m = (l[c] > low) & (l[c] < high)
        g.append(float(np.sum(s[c][m] * l[c][m]) / np.sum(l[c][m] ** 2)) if m.any() else 1.0)
    return np.asarray(g)


def vendor_noise(path, span):
    """The camera's own noise model and exposure offset from a DNG's tags (None where absent).

    NoiseProfile (51041) gives var = S x + O in normalized units (black 0, white 1), so
    K = S * span and read noise sqrt(O) / S electrons (Project 1, image_metadata
    .compare_noise_profile). BaselineExposure (50730) is the EV the raw converter adds on top
    of the raw values: an ISO reached partly through it raises the rendered image, not the DN.

    Returns
    -------
    dict with K_vendor, read_vendor_e, baseline_ev.
    """
    out = {"K_vendor": None, "read_vendor_e": None, "baseline_ev": None}
    pairs = meta.noise_profile(path)
    if pairs:
        S, O = pairs[0]
        out["K_vendor"] = float(S * span)
        out["read_vendor_e"] = float(np.sqrt(O) / S) if O > 0 else None
    hit = meta.read_tiff_tags(path, (TAG_BASELINE_EXPOSURE,)).get(TAG_BASELINE_EXPOSURE)
    if hit is not None:
        out["baseline_ev"] = float(hit[0][0])
    return out


def analog_iso(iso, baseline_ev):
    """The ISO the sensor's analog gain delivers: ISO / 2^BaselineExposure (review R1 finding).

    Above some ISO this camera stops raising its analog gain and records the rest as DNG
    BaselineExposure, an EV the raw converter adds to the rendered image but never to the DN.
    The raw noise, and K, then follow ISO / 2^BE, not ISO. A missing tag counts as 0 EV.
    """
    return float(iso) / 2.0 ** (baseline_ev or 0.0)


def flat_pair_whiteness(paths, black, saturation, crop=512, max_pairs=8, low=0.02, high=0.85):
    """The whiteness test on flat-field pairs: no scene to cancel and no frame resampled.

    Consecutive files are pairs (Project 1's photon transfer convention). For each pair whose
    central signal lies in [low, high] of full scale, the central crop x crop plane pixels of
    both frames are taken; the second frame stands in for the leave-one-out mean with n = 2,
    so d = A - B carries 2 frames' noise and noise_model_from_burst divides by
    n / (n - 1) = 2; the fit is binned by the pair mean (see the code comment). Up to max_pairs pairs, spread evenly over exposure, are placed side by
    side (crop is even, so every block of up to 16 mosaic px stays inside one pair), giving
    signal levels from every exposure in one fit. On a burst, leftovers of the scene
    (alignment error, light drift) also grow with block size and can mimic a smoothing
    filter; on a flat pair they cannot, so here K_k rising with k means filtered raw.

    Parameters
    ----------
    paths : raw files sorted by name; consecutive files are pairs.
    black : 4 per-channel black levels (R, G1, G2, B), DN. saturation : DN.

    Returns
    -------
    dict: noise_whiteness's result plus iso, n_pairs, signals (central mean of each pair used).
    """
    b = np.broadcast_to(np.asarray(black, float).reshape(-1), (4,)).reshape(4, 1, 1)
    load = lambda p: (bu.load_rggb_planes_dn(p)[0].astype(np.float32) - b) / (saturation - b)
    candidates = []
    for p1, p2 in zip(paths[0::2], paths[1::2]):
        a = load(p1)
        r0, c0 = (a.shape[1] - crop) // 2, (a.shape[2] - crop) // 2
        a = a[:, r0:r0 + crop, c0:c0 + crop]
        m = float(a.mean())
        if low <= m <= high and np.mean(a >= 0.999) < 1e-3:
            candidates.append((m, p1, p2, (r0, c0)))
    if not candidates:
        raise ValueError(f"no flat-field pair between {low:.0%} and {high:.0%} of full scale")
    candidates.sort(key=lambda c: c[0])
    pick = sorted({int(i) for i in np.linspace(0, len(candidates) - 1, min(max_pairs, len(candidates)))})
    A, B, signals = [], [], []
    for m, p1, p2, (r0, c0) in (candidates[i] for i in pick):
        A.append(load(p1)[:, r0:r0 + crop, c0:c0 + crop])
        B.append(load(p2)[:, r0:r0 + crop, c0:c0 + crop])
        signals.append(m)
    A, B = np.concatenate(A, axis=2).astype(np.float64), np.concatenate(B, axis=2).astype(np.float64)
    # Bin by the pair mean, not by B: given B, A - B has only A's variance, so binning by a
    # noisy B would halve the measured variance in narrow bins. (A + B)/2 and A - B are
    # uncorrelated for equal variances, so "single" = mean + (A - B) keeps d = A - B, var 2 s^2.
    A = A / frame_gains(A, B)[:, None, None]              # exposure drift between A and B first
    mean = 0.5 * (A + B)
    w = noise_whiteness(mean + (A - B), mean, 2, saturation - float(np.mean(black)))
    w.update({"iso": int(meta.raw_metadata(paths[0]).iso), "n_pairs": len(A), "signals": signals})
    return w
