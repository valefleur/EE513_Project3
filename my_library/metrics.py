"""metrics.py -- image-quality numbers that carry an uncertainty (Project 2).

The Project 2 assignment (Prof. James McNames, EE 513, Fall 2026, "What to hand in") requires
that every number say "what it was measured against" and carry an uncertainty. For one image
there is no repeat to take a spread over, so the uncertainty here is a SCENE-SAMPLING one:
split the frame into equal tiles, score each tile, and ask how much the whole-frame number
would move if the scene's content had been distributed differently. It answers "how much does
this number depend on which part of the scene was scored", not "how much would a reshoot change
it". Neighboring tiles share only their boundaries, so they are treated as independent.

PSNR follows my_library.demosaic.psnr (no clipping). SSIM is scikit-image's implementation of
Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image quality assessment: from error
visibility to structural similarity," IEEE Trans. Image Processing 13(4), 2004, with the
paper's settings (11 x 11 Gaussian window, sigma 1.5, K1 = 0.01, K2 = 0.03).
Written with help from Claude (Anthropic).
"""
import numpy as np
from skimage.metrics import structural_similarity

import my_library.demosaic as dm

DB_PER_LN = 10 / np.log(10)      # d(10 log10 x) / d(ln x): a relative change in MSE -> dB
DEFAULT_TILES = (6, 8)           # rows x columns; square-ish tiles on a 4:3 frame


def tile_slices(shape, tiles=DEFAULT_TILES, margin=0):
    """Equal, non-overlapping tiles covering an image after a margin is removed.

    The region inside `margin` is cut into tiles[0] x tiles[1] tiles of equal size; up to
    tiles - 1 leftover rows/columns at the bottom/right are left out so every tile has the
    same pixel count (then the whole-region mean of a per-pixel quantity is the mean of the
    tile means).

    Parameters
    ----------
    shape : (H, W, ...) image shape.
    tiles : (rows, cols) number of tiles.
    margin : int, pixels excluded on every side first.

    Returns
    -------
    list of (row_slice, col_slice), row-major.
    """
    h, w = shape[0] - 2 * margin, shape[1] - 2 * margin
    th, tw = h // tiles[0], w // tiles[1]
    if th < 1 or tw < 1:
        raise ValueError(f"image {shape[:2]} with margin {margin} is too small for {tiles} tiles")
    return [(slice(margin + i * th, margin + (i + 1) * th), slice(margin + j * tw, margin + (j + 1) * tw))
            for i in range(tiles[0]) for j in range(tiles[1])]


def psnr_with_uncertainty(estimate, reference, peak=1.0, margin=0, tiles=DEFAULT_TILES):
    """Whole-region PSNR and its scene-sampling standard error.

    Math:
        PSNR = 10 log10(peak^2 / MSE),   MSE over every pixel and channel inside the margin
                                          (identical to dm.psnr).
        Tile k has MSE_k. The tiles are equal in size, so MSE ~ mean_k MSE_k, and
            sd(MSE)  = sd_k(MSE_k) / sqrt(n_tiles)            (standard error of a mean)
            sd(PSNR) = (10 / ln 10) * sd(MSE) / MSE           (first-order propagation)
    For independent Gaussian errors this reproduces dm.psnr_sampling_error(n_values) (tested);
    on a real image it is larger, because errors cluster on edges and texture.

    Parameters
    ----------
    estimate, reference : float arrays (H, W) or (H, W, C), same shape.
    peak : float, largest possible signal value (1.0 for normalized linear light).
    margin : int, pixels excluded on every side.
    tiles : (rows, cols).

    Returns
    -------
    dict with "psnr" (dB), "sd" (dB), "mse", "tile_mse" (array), "n_tiles".
    """
    e, r = np.asarray(estimate, float), np.asarray(reference, float)
    value = dm.psnr(e, r, peak, margin)
    sq = (e - r) ** 2
    tile_mse = np.array([sq[sl].mean() for sl in tile_slices(sq.shape, tiles, margin)])
    mse = peak ** 2 * 10 ** (-value / 10)
    sd_mse = tile_mse.std(ddof=1) / np.sqrt(tile_mse.size)
    return {"psnr": value, "sd": float(DB_PER_LN * sd_mse / mse), "mse": float(mse),
            "tile_mse": tile_mse, "n_tiles": int(tile_mse.size)}


def psnr_difference(result_a, result_b):
    """PSNR of method a minus method b on the same image, with a PAIRED standard error.

    Math: the whole-frame difference is 10 log10(MSE_b / MSE_a). Per tile,
        d_k = 10 log10(MSE_b,k / MSE_a,k),
    and the standard error is sd_k(d_k) / sqrt(n_tiles). Pairing removes the content
    variability both methods share (a hard tile is hard for both), so this is much smaller
    than combining the two separate uncertainties in quadrature.

    Parameters
    ----------
    result_a, result_b : dicts from psnr_with_uncertainty on the same image and tiles.

    Returns
    -------
    (difference_db, sd_db) : floats.
    """
    d = 10 * np.log10(result_b["tile_mse"] / result_a["tile_mse"])
    return float(result_a["psnr"] - result_b["psnr"]), float(d.std(ddof=1) / np.sqrt(d.size))


def ssim_with_uncertainty(estimate, reference, data_range=1.0, margin=0, tiles=DEFAULT_TILES):
    """Mean SSIM and its scene-sampling standard error.

    Math (Wang et al. 2004), per window and channel:
        SSIM = (2 mu_x mu_y + C1)(2 s_xy + C2) / ((mu_x^2 + mu_y^2 + C1)(s_x^2 + s_y^2 + C2)),
        C1 = (0.01 L)^2, C2 = (0.03 L)^2, L = data_range,
    with Gaussian-weighted local means and (co)variances. The SSIM map is computed once on the
    whole image (scikit-image, channel_axis=-1); the reported value is its mean inside the
    margin, and the standard error is sd_k(tile means) / sqrt(n_tiles).

    Parameters
    ----------
    estimate, reference : float arrays (H, W) or (H, W, 3), same shape.
    data_range : float, L above (1.0 for normalized linear light). Values outside [0, L]
        (e.g. MHC overshoot) are allowed and simply score as error.
    margin : int, pixels excluded on every side.
    tiles : (rows, cols).

    Returns
    -------
    dict with "ssim", "sd", "tile_ssim" (array), "n_tiles".
    """
    e, r = np.asarray(estimate, float), np.asarray(reference, float)
    channel_axis = -1 if e.ndim == 3 else None
    _, smap = structural_similarity(r, e, data_range=data_range, channel_axis=channel_axis,
                                    gaussian_weights=True, sigma=1.5,
                                    use_sample_covariance=False, full=True)
    h, w = smap.shape[:2]
    value = float(smap[margin:h - margin, margin:w - margin].mean())
    tile_ssim = np.array([smap[sl].mean() for sl in tile_slices(smap.shape, tiles, margin)])
    return {"ssim": value, "sd": float(tile_ssim.std(ddof=1) / np.sqrt(tile_ssim.size)),
            "tile_ssim": tile_ssim, "n_tiles": int(tile_ssim.size)}
