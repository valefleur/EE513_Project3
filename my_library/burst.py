"""Burst loading, alignment and averaging (HW7).

Attribution: the METHODS in this module (green-site extraction, Hann-windowed phase
correlation with cv2.phaseCorrelate, undoing the shift with cv2.warpAffine, averaging the
aligned frames) are specified by Professor James McNames' EE 513 HW7 assignment. His
notebooks (11_*, 12_*) contain Bayer mosaicking from RGB and DnCNN training code but no
burst alignment or averaging, so no code here is copied from them.
"""
import functools

import cv2
import numpy as np
import pandas as pd
import rawpy
from scipy.ndimage import fourier_shift
from skimage.registration import phase_cross_correlation
from scipy import fft as sfft

import my_library.demosaic as dm
import my_library.linear_light as ll


def load_burst_green(paths, saturation, which=0, black_level=None, clip=False):
    """Load N raw frames and return the same green sites from each, as linear light.

    Parameters
    ----------
    paths : list of path-like   the burst, one raw file per frame.
    saturation : float          measured saturation in DN (NOT the WhiteLevel tag).
    which : 0 or 1              which green of the tile.
    black_level : float|None    DN to subtract; None uses each file's declared level.
    clip : bool                 False (default) keeps noise below black; the burst will
                                be averaged and clipping would bias dark pixels upward.

    Attribution: green-site slicing and normalization per Professor James McNames' HW7
    assignment (Part 1); built on this repo's green_plane_from_raw.

    Returns
    -------
    stack : (N, H/2, W/2) float32   (each plane has 1/4 of the mosaic's pixels: one green site per 2x2 tile)
    info : dict   pattern, black_level, saturation, n_frames, shape, raw_shape.
    Raises ValueError if any frame's CFA pattern, black level or shape differs from frame 0.
    """
    stack, first = [], None
    for p in paths:
        with rawpy.imread(str(p)) as raw:
            plane = ll.green_plane_from_raw(raw, which, black_level, saturation, clip, verbose=False)
            key = (dm.cfa_pattern(raw), tuple(raw.black_level_per_channel), raw.raw_image_visible.shape)
        first = first or key
        if key != first:
            raise ValueError(f"{p}: (pattern, black, shape) {key} differs from first frame {first}")
        stack.append(plane.astype(np.float32))
    stack = np.stack(stack)
    return stack, dict(pattern=first[0], black_level=black_level, saturation=float(saturation),
                       n_frames=len(stack), shape=stack.shape[1:], raw_shape=first[2])


@functools.lru_cache(maxsize=8)
def _hann_window(shape):
    """Hann window for an image of NumPy `shape` = (H, W).

    OpenCV's size arguments (createHanningWindow, warpAffine's dsize) are (width, height),
    the opposite of NumPy's (rows, cols) = (H, W). The swap happens here and nowhere else.
    """
    h, w = shape
    return cv2.createHanningWindow((w, h), cv2.CV_32F)


def dft_safe_size(n):
    """Largest m <= n with cv2.getOptimalDFTSize(m) == m and m even.

    cv2.phaseCorrelate zero-pads every axis up to getOptimalDFTSize(n). When that padded
    size is ODD, the returned shift on that axis is wrong by +0.5 px (verified on synthetic
    data with a known shift; see tests and DECISIONS_AND_VERIFICATION.md). Note the odd
    size is the PADDED size, not the image size: 2016 is even but pads to 2025. 2000 needs
    no padding and is even. Cropping to a size that equals its own optimal DFT size avoids
    both the padding and the bias.
    """
    for m in range(n, 1, -1):
        if m % 2 == 0 and cv2.getOptimalDFTSize(m) == m:
            return m
    raise ValueError(f"no DFT-safe size at or below {n}")


def _center_crop(shape):
    """Slices that center-crop an image of NumPy `shape` = (H, W) to (dft_safe_size(H), dft_safe_size(W))."""
    h, w = (dft_safe_size(n) for n in shape)
    r0, c0 = (shape[0] - h) // 2, (shape[1] - w) // 2
    return slice(r0, r0 + h), slice(c0, c0 + w)


def estimate_shift(ref, img, crop_to_safe_size=True):
    """Sub-pixel translation of `img` relative to `ref` by phase correlation.

    Math: if img(x) = ref(x - d), their Fourier transforms differ only by a phase ramp,
    F_img(k) = F_ref(k) exp(-i 2 pi k.d). The normalized cross-power spectrum
    F_ref* F_img / |F_ref* F_img| is therefore a pure complex exponential whose inverse
    FFT is a sharp peak at d; cv2 interpolates around the peak to get a fraction of a
    pixel. The Hann window tapers the borders to zero so the FFT's implied periodic
    wrap-around does not create a false strong edge (spectral leakage).

    The shift is measured on a center crop whose sides are DFT-safe (dft_safe_size) because
    cv2.phaseCorrelate is off by +0.5 px on any axis that pads to an odd size. A translation
    measured on the crop is the translation of the whole image. For the 1512 x 2016 green
    plane the crop is 1500 x 2000.

    Inputs are copied before the call: in OpenCV 5.0 phaseCorrelate multiplies its input
    arrays by the window IN PLACE when no padding is needed, which would silently corrupt
    the caller's frames.

    Attribution: method (cv2.phaseCorrelate on a Hann-windowed pair) per Professor James
    McNames' HW7 assignment (Part 1, item 2).

    Parameters
    ----------
    ref, img : (H, W) float arrays, same shape.
    crop_to_safe_size : set False only to demonstrate the odd-padding bias on the full frame.

    Returns
    -------
    (dx, dy, response) : how far img's content sits right (+dx) and down (+dy) of ref's,
        in pixels, and the correlation peak height. With a window the peak is not
        normalized to 1, so compare it ACROSS frames; a frame far below its siblings has
        an unreliable shift.
    """
    sl = _center_crop(ref.shape) if crop_to_safe_size else (slice(None), slice(None))
    a = np.array(ref[sl], dtype=np.float32, copy=True)
    b = np.array(img[sl], dtype=np.float32, copy=True)
    (dx, dy), response = cv2.phaseCorrelate(a, b, _hann_window(a.shape))
    return dx, dy, response


FOURIER = "fourier"      # undo_shift's all-pass alternative to the cv2 interpolation flags (review R17)
FOURIER_PAD = 32         # px of reflect padding before an FFT shift, against wrap-around


def fourier_shift_image(img, dx, dy, pad=FOURIER_PAD):
    """Move img's content by (+dx, +dy) pixels with an exact (all-pass) Fourier phase ramp.

    Shift theorem: g(x - t) has transform G(u) exp(-2 pi i u t), so multiplying the 2-D DFT by
    exp(-2 pi i (u dx + v dy)) and inverting moves the content by (dx, dy) with |H| = 1 at every
    frequency: no blur of the scene (bilinear's kernel [1 - f, f] has MTF |1 - 2f| at Nyquist
    per axis) and white noise keeps its variance and stays white. The DFT is periodic, so the
    image is reflect-padded by `pad` (and up to a fast FFT length) and cropped back; the
    leftover ringing near the edges is why callers still cut a margin. It assumes band-limited
    content; Bayer planes are not quite (no anti-alias filter before the 2x subsampling), but for
    the < 0.2 px shifts of a hand-held burst the error is small: on the sample burst the noisy
    frame's error against a Fourier-shifted truth matched the noise model within 2%.

    Parameters
    ----------
    img : 2-D float array. dx, dy : shift in pixels (+x right, +y down). pad : int.

    Returns
    -------
    float64 array, img's shape.
    """
    a = np.asarray(img, np.float64)
    h, w = a.shape
    H, W = sfft.next_fast_len(h + 2 * pad, real=True), sfft.next_fast_len(w + 2 * pad, real=True)
    big = np.pad(a, ((pad, H - h - pad), (pad, W - w - pad)), mode="reflect")
    u = np.fft.fftfreq(H)[:, None]
    v = np.fft.rfftfreq(W)[None, :]
    ramp = np.exp(-2j * np.pi * (u * dy + v * dx))
    return sfft.irfft2(sfft.rfft2(big) * ramp, s=(H, W))[pad:pad + h, pad:pad + w]


def undo_shift(img, dx, dy, interpolation=cv2.INTER_LINEAR):
    """Move img back by the shift that estimate_shift reported, so it lines up with ref.

    Pass estimate_shift's (dx, dy) straight in; the sign reversal lives here. estimate_shift
    says "img's content sits dx right / dy down of ref's", and cv2.warpAffine with
    M = [[1, 0, t_x], [0, 1, t_y]] moves content by +t, so undoing needs t = -(dx, dy).

    Attribution: cv2.warpAffine step per Professor James McNames' HW7 assignment.

    interpolation=FOURIER moves it with fourier_shift_image instead: all-pass, so neither the
    scene nor the noise is smoothed. Use it for anything a method is scored against (review
    R17): a bilinear truth is blurred, which favors smoother outputs.

    Resampling details (cv2.warpAffine); `interpolation` selects the kernel:
      INTER_LINEAR (default, also OpenCV's default): each output pixel is
        a weighted mean of its 4 nearest inputs. Cubic/Lanczos sharpen better but overshoot
        and ring near edges, which would put values below black and above saturation.
      BORDER_REFLECT: the strip the shift uncovers needs *some* value. OpenCV's default,
        BORDER_CONSTANT, would fill it with 0 (a dark band that biases the average); reflection
        fills it with plausible values. The Hann window is irrelevant here: it only tapers the
        FFT used to MEASURE the shift. Either way, crop ceil(max|shift|) pixels at the edges
        before measuring anything.

    Cost: a fractional shift low-pass filters the frame. For white noise the standard
    deviation is scaled by sqrt((1-f)^2 + f^2) per axis (f = fractional part), down to 0.707 at
    a half pixel, and neighboring pixels become correlated. Aligned frames are therefore
    quieter than raw frames; use unwarped frames when measuring a raw frame's noise.
    """
    if isinstance(interpolation, str) and interpolation == FOURIER:
        return fourier_shift_image(img, -dx, -dy).astype(np.asarray(img).dtype)
    M = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float64)
    h, w = img.shape
    return cv2.warpAffine(img, M, (w, h), flags=interpolation,   # dsize is (width, height)
                          borderMode=cv2.BORDER_REFLECT)


def apply_shifts(stack, shifts, interpolation=cv2.INTER_LINEAR):
    """Undo per-frame (dx, dy) shifts (as reported by estimate_shift) on an (N, H, W) stack.

    Frames whose shift is exactly (0, 0) (frame 0) are copied untouched.
    """
    aligned = np.empty(stack.shape, np.float32)
    for i, (dx, dy) in enumerate(shifts):
        aligned[i] = stack[i] if (dx == 0 and dy == 0) else undo_shift(stack[i], dx, dy, interpolation)
    return aligned


def average_aligned(stack, shifts, interpolation=cv2.INTER_LINEAR):
    """Per-pixel mean of the frames after undoing `shifts`, without storing the aligned stack.

    Same result as average_burst(apply_shifts(stack, shifts)) but accumulates frame by frame
    in float64, so a second alignment variant costs one image of memory instead of N.
    """
    acc = np.zeros(stack.shape[1:], np.float64)
    for frame, (dx, dy) in zip(stack, shifts):
        acc += frame if (dx == 0 and dy == 0) else undo_shift(frame, dx, dy, interpolation)
    return acc / len(stack)


def half_iqr(x):
    """Half the interquartile range of x, ignoring NaNs: a robust 'typical spread' for
    frame-to-frame variability. For Gaussian data it equals 0.6745 standard deviations
    (multiply by 1.4826 to estimate sigma)."""
    q1, q3 = np.nanpercentile(x, [25, 75])
    return float((q3 - q1) / 2)


def align_to_first(stack, interpolation=cv2.INTER_LINEAR):
    """Align every frame of a (N, H, W) float stack to frame 0.

    Each frame's shift is measured with estimate_shift and undone with undo_shift.
    Frame 0 is returned untouched. Method per Professor James McNames' HW7 assignment
    (Part 1, item 2).

    Returns
    -------
    aligned : (N, H, W) float32
    shifts : (N, 2) array of (dx, dy) in pixels, row 0 = (0, 0)
    responses : (N,) phase-correlation peak heights (row 0 = NaN, nothing was measured)
    """
    shifts, responses = measure_shifts(stack)
    return apply_shifts(stack, shifts, interpolation), shifts, responses


def measure_shifts(stack):
    """(dx, dy) of every frame of a (N, H, W) stack relative to frame 0, by estimate_shift.

    Split out of align_to_first so a caller can measure without warping.

    Returns
    -------
    shifts : (N, 2) array of (dx, dy) in pixels, row 0 = (0, 0)
    responses : (N,) phase-correlation peak heights (row 0 = NaN, nothing was measured)
    """
    shifts = np.zeros((len(stack), 2))
    responses = np.full(len(stack), np.nan)
    for i in range(1, len(stack)):
        dx, dy, resp = estimate_shift(stack[0], stack[i])
        shifts[i], responses[i] = (dx, dy), resp
    return shifts, responses


def valid_margin(shifts):
    """Pixels to crop from every edge so no reflected-border fill remains after alignment:
    ceil of the largest |dx| or |dy|, plus 1 for the bilinear kernel's footprint."""
    return int(np.ceil(np.abs(shifts).max())) + 1


def average_burst(aligned):
    """Per-pixel mean over frames of an aligned (N, H, W) stack, accumulated in float64.

    Method per Professor James McNames' HW7 assignment (Part 1, item 3).

    For N frames with independent zero-mean noise of standard deviation sigma, the mean has
    noise sigma / sqrt(N): 16 frames -> 1/4, 64 frames -> 1/8. (Residual noise of the
    reference is quantified in a later problem.)
    """
    return aligned.mean(axis=0, dtype=np.float64)


def find_detail_crop(img, size, margin=0, max_value=0.98):
    """Top-left (row, col) of the size x size window with the most fine detail.

    Detail = mean gradient magnitude (Sobel) of `img` averaged over each window with a box
    filter. Windows must lie inside `margin` pixels of the edge and contain no pixel above
    `max_value` (clipped highlights have no detail to show). Intended for the burst AVERAGE:
    on a single noisy frame, noise would score as detail.
    """
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    score = cv2.boxFilter(np.hypot(gx, gy), -1, (size, size), borderType=cv2.BORDER_CONSTANT)
    clipped = cv2.dilate((img > max_value).astype(np.uint8), np.ones((size, size), np.uint8))
    h, w = img.shape
    # boxFilter puts the window mean at its CENTER; convert to top-left corners.
    ok = np.zeros((h, w), bool)
    r0, r1, c0, c1 = margin + size // 2, h - margin - size + size // 2, margin + size // 2, w - margin - size + size // 2
    ok[r0:r1 + 1, c0:c1 + 1] = True
    ok &= clipped == 0
    score = np.where(ok, score, -np.inf)
    cr, cc = np.unravel_index(np.argmax(score), score.shape)
    return int(cr - size // 2), int(cc - size // 2)


def half_split_noise_check(aligned, margin=0):
    """Real-data check that averaging behaves as independent noise predicts.

    Split the N aligned frames into two halves A and B (N1 and N2 frames) and average each.
    With temporal variance s^2 per pixel (ddof=1), Var(mean_A - mean_B) = s^2 (1/N1 + 1/N2).
    Returns measured / predicted for two splits:
      'even_odd'     interleaved frames: insensitive to slow drift, tests independence.
      'first_second' first half vs second half: inflated if brightness or position drifts
                     during the burst (lighting flicker, tripod creep).
    Ratios near 1 mean the 1/sqrt(N) rule holds for this burst; well above 1 means
    something besides independent noise varies between frames.
    """
    a = aligned[:, margin:aligned.shape[1] - margin, margin:aligned.shape[2] - margin].astype(np.float64)
    n = a.shape[0]
    s2 = a.var(axis=0, ddof=1).mean()
    out = {}
    for name, ia, ib in (("even_odd", np.arange(0, n, 2), np.arange(1, n, 2)),
                         ("first_second", np.arange(0, n // 2), np.arange(n // 2, n))):
        d = a[ia].mean(axis=0) - a[ib].mean(axis=0)
        out[name] = float((d ** 2).mean() / (s2 * (1 / len(ia) + 1 / len(ib))))
    return out


def crosscheck_shifts_skimage(stack, shifts, upsample_factor=100):
    """Re-measure each frame's shift with scikit-image and compare to cv2's.

    skimage.registration.phase_cross_correlation is an independent implementation (its
    sub-pixel step is a matrix-multiply DFT around the peak, not cv2's centroid), and needs
    the same Hann taper to avoid wrap-around. It reports the shift that registers img onto
    ref, the opposite sign of estimate_shift, so we negate it.

    Returns (N, 2) array of (cv2 - skimage) differences in (dx, dy) pixels; row 0 is 0.
    """
    h, w = stack.shape[1:]
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    ref = stack[0] * win
    diff = np.zeros_like(shifts)
    for i in range(1, len(stack)):
        sk, _, _ = phase_cross_correlation(ref, stack[i] * win, upsample_factor=upsample_factor)
        diff[i] = shifts[i] - (-sk[1], -sk[0])          # skimage is (row, col) = (dy, dx)
    return diff


def estimate_shift_ecc(ref, img, gauss_filt_size=5, iterations=200, eps=1e-6):
    """Third, independent shift estimate: ECC (enhanced correlation coefficient) maximization.

    Uses OpenCV's cv2.findTransformECC.

    Unlike phase correlation (a Fourier-phase method that weights every frequency equally,
    including noise-dominated ones), ECC searches for the translation that maximizes the
    normalized correlation of the *intensities* by Gauss-Newton iteration, after a Gaussian
    smoothing (`gauss_filt_size`) that suppresses noise. Agreement between two methods that
    fail in different ways is better evidence than either alone. For MOTION_TRANSLATION the
    returned translation has the same sign convention as estimate_shift (checked by test).

    Returns
    -------
    (dx, dy) in pixels, or (nan, nan) if ECC does not converge.
    """
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
    try:
        _, warp = cv2.findTransformECC(ref.astype(np.float32), img.astype(np.float32), warp,
                                       cv2.MOTION_TRANSLATION, crit, None, gauss_filt_size)
    except cv2.error:
        return np.nan, np.nan
    return float(warp[0, 2]), float(warp[1, 2])


def alignment_residuals(stack, shifts, interpolation=cv2.INTER_LINEAR, margin=4, sigma=2.0):
    """RMS difference to frame 0 of each frame after undoing `shifts`, on Gaussian-smoothed images.

    This scores an alignment by its OUTCOME, needing no ground-truth shift: if the shifts are right,
    the aligned frame should match frame 0 better than the unaligned one. Smoothing (Gaussian,
    `sigma` pixels) keeps noise from dominating, and the same smoothing is applied to every candidate,
    so methods are compared on equal footing. Note the warp itself also smooths; at equal `sigma` that
    is part of what is being scored (a method that blurs away detail can look 'better').

    Returns (N,) array; entry 0 is NaN.
    """
    ref = cv2.GaussianBlur(stack[0].astype(np.float32), (0, 0), sigma)
    m = slice(margin, -margin), slice(margin, -margin)
    out = np.full(len(stack), np.nan)
    for i in range(1, len(stack)):
        img = undo_shift(stack[i], *shifts[i], interpolation) if np.any(shifts[i]) else stack[i]
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
        out[i] = np.sqrt(np.mean((img[m] - ref[m]) ** 2))
    return out


def frame_gains(stack, margin=0):
    """Mean level of each frame relative to frame 0 (interior only). 1.0 means no brightness
    change; a steady trend means lighting or exposure drifted during the burst."""
    inner = stack[:, margin:stack.shape[1] - margin, margin:stack.shape[2] - margin]
    m = inner.reshape(len(stack), -1).mean(axis=1, dtype=np.float64)
    return m / m[0]


# ---- noise from the difference of two aligned frames (HW7 problem 4) --------------------------
MAD_TO_SIGMA = 0.6745      # median(|x - median(x)|) of N(0, sigma^2) equals 0.6745 * sigma


def pair_difference(a, b):
    """(a - b) / sqrt(2) for two aligned frames of the same scene, in float64.

    Math: if a = s + n_a and b = s + n_b with the same scene s and independent noise of
    variance sigma^2, then a - b = n_a - n_b has variance 2 sigma^2 and the scene cancels.
    Dividing by sqrt(2) gives a quantity whose standard deviation is sigma.

    Method (difference of two aligned frames over sqrt(2)) per Professor James McNames' HW7
    assignment (Part 1, item 4).
    """
    return (a.astype(np.float64) - b.astype(np.float64)) / np.sqrt(2.0)


def std_and_mad_sigma(d):
    """Two estimates of sigma from the values `d` (any shape), ignoring NaNs.

    std : sample standard deviation (ddof=1), the classical estimate. One large outlier or a
          heavy tail of large values inflates it, because deviations are squared.
    mad : median(|d - median(d)|) / 0.6745. The median ignores up to half the data being
          wild, so it reports the width of the central bulk. The divisor makes the two
          estimates agree when d really is Gaussian (0.6745 = the 75th percentile of N(0,1)).

    Attribution: both estimators per Professor James McNames' HW7 assignment (item 4).

    Returns (std, mad).
    """
    d = np.asarray(d, np.float64).ravel()
    d = d[~np.isnan(d)]
    return float(d.std(ddof=1)), float(np.median(np.abs(d - np.median(d))) / MAD_TO_SIGMA)


def noise_regions(average, margin, edge_percentile=90.0):
    """Boolean masks that split the image into regions where noise estimates mean different things.

    Built from the burst `average` (little noise left, so its gradient is mostly scene):
      'all'       every pixel at least `margin` from the edge (no reflected-border fill)
      'flat'      'all' pixels whose gradient magnitude is below the median (smooth scene)
      'edges'     'all' pixels above the `edge_percentile` gradient percentile (strong edges,
                  where a sub-pixel misalignment leaves the largest difference)
      'flat_mid'  'flat' pixels with brightness between the 25th and 75th percentile (smooth
                  AND similar brightness, so neither edges nor the brightness dependence of
                  photon noise mix different noise levels together)
    Gradient = Sobel magnitude (cv2) of the average, in linear light per pixel.
    """
    avg = average.astype(np.float32)
    grad = np.hypot(cv2.Sobel(avg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(avg, cv2.CV_32F, 0, 1, ksize=3))
    allm = np.zeros(avg.shape, bool)
    allm[margin:avg.shape[0] - margin, margin:avg.shape[1] - margin] = True
    flat = allm & (grad < np.median(grad[allm]))
    edges = allm & (grad > np.percentile(grad[allm], edge_percentile))
    lo, hi = np.percentile(avg[flat], [25, 75])
    return {"all": allm, "flat": flat, "edges": edges, "flat_mid": flat & (avg >= lo) & (avg <= hi)}


def tail_statistics(d, valid, edges, k=4.0):
    """Where do the unusually large differences live?

    Tail = pixels (inside `valid`) with |d - median| > k * (MAD-based sigma). For Gaussian data
    the tail fraction is 2*(1 - Phi(k)) = 6.3e-5 at k = 4.

    Returns (tail_fraction, edge_share, edge_area_share):
      tail_fraction    tail pixels / valid pixels
      edge_share       fraction of tail pixels that lie in `edges`
      edge_area_share  fraction of valid pixels that lie in `edges`
    If large differences came from independent noise, edge_share would equal edge_area_share; a
    much larger edge_share points at misregistration (or edge-dependent resampling blur).
    """
    vals = d[valid]
    _, mad = std_and_mad_sigma(vals)
    tail = valid & (np.abs(d - np.median(vals)) > k * mad)
    n_tail = int(tail.sum())
    share = float((tail & edges).sum() / n_tail) if n_tail else float("nan")
    return n_tail / int(valid.sum()), share, float((edges & valid).sum() / valid.sum())


def bilinear_noise_gain(shifts):
    """Predicted factor by which undoing `shifts` (cv2.INTER_LINEAR) scales white-noise std.

    Bilinear resampling at a fractional offset f on an axis averages two neighbors with weights
    (1 - f, f), so independent noise variance is multiplied by (1 - f)^2 + f^2 on that axis
    (f = |shift| mod 1). The two axes multiply. A shift of 0.05 px already lowers the noise std by
    about 5% (the loss is first order in f); a half-pixel shift lowers it by half.

    Parameters
    ----------
    shifts : (N, 2) array of (dx, dy) in pixels.

    Returns (N,) array of std gains (1.0 for an exact integer shift).
    """
    f = np.abs(np.asarray(shifts, np.float64)) % 1.0
    return np.prod(np.sqrt((1 - f) ** 2 + f ** 2), axis=1)


def shift_summary(magnitudes, disagreement):
    """Median and largest shift, each with its uncertainty, computed once for reuse.

    Parameters
    ----------
    magnitudes : (N,) shift lengths in pixels, one per frame (frame 0, the reference, excluded).
    disagreement : (N,) per-frame uncertainty, e.g. how far independent estimators land from the
        estimate being summarized (same units).

    Returns
    -------
    dict with 'median' and 'median_unc' (median of the per-frame disagreement), 'largest' and
    'largest_unc' (the disagreement at that same frame), and 'worst_frame' (1-based, as printed).
    """
    worst = int(np.argmax(magnitudes))
    return {"median": float(np.median(magnitudes)), "median_unc": float(np.median(disagreement)),
            "largest": float(magnitudes[worst]), "largest_unc": float(disagreement[worst]),
            "worst_frame": worst + 1}


def gaussian_noisy_copies(clean, sigma, n_copies, rng):
    """`n_copies` independent noisy versions of `clean`: clean + N(0, sigma^2), unclipped.

    Each copy gets its own draw from `rng`, so the noise in different copies is independent
    (their correlation is 0 apart from sampling error of order 1/sqrt(pixels)). Not clipped to
    [0, 1]: clipping would make the noise non-Gaussian and biased where the signal is near black.
    Two copies of one clean image are also the pair needed for Noise2Noise-style training.

    Parameters
    ----------
    clean : (H, W) array, linear light in [0, 1].
    sigma : noise standard deviation in the same units as `clean`.
    n_copies : how many copies. rng : numpy Generator (pass a seeded one for reproducibility).

    Returns a list of n_copies float64 arrays shaped like `clean`.
    """
    return [clean + rng.normal(0.0, sigma, clean.shape) for _ in range(n_copies)]


def random_crop_corners(shape, n, size, rng, margin=0, max_tries=100_000):
    """Top-left (row, col) corners of `n` random, NON-overlapping size x size crops of an image of `shape`.

    Crops lie at least `margin` pixels inside the image edge (so border effects, e.g. a network's
    zero padding or a reflected-border fill, never touch them) and never overlap each other, so the
    crops see different pixels and their scores are not artificially correlated. Placement is by
    rejection sampling from `rng` (a seeded numpy Generator gives the same crops every run).

    Returns a list of n (row, col) tuples; raises ValueError if they cannot be placed.
    """
    h, w = shape[:2]
    rows_max, cols_max = h - margin - size, w - margin - size
    if rows_max < margin or cols_max < margin:
        raise ValueError(f"a {size} x {size} crop does not fit inside {shape} with margin {margin}")
    corners = []
    for _ in range(max_tries):
        r, c = int(rng.integers(margin, rows_max + 1)), int(rng.integers(margin, cols_max + 1))
        if all(abs(r - r0) >= size or abs(c - c0) >= size for r0, c0 in corners):
            corners.append((r, c))
            if len(corners) == n:
                return corners
    raise ValueError(f"could not place {n} non-overlapping {size} x {size} crops in {shape}")


def correlated_noise(shape, std, smooth_sigma, rng):
    """Spatially correlated noise: Gaussian white noise smoothed with a Gaussian of `smooth_sigma` pixels, then
    rescaled so its standard deviation is exactly `std`.

    Math: smoothing white noise with a kernel k gives noise whose neighbors are correlated; for a Gaussian
    kernel of standard deviation s the autocorrelation at distance d is exp(-d^2 / (4 s^2)), e.g. 0.78 between
    adjacent pixels for s = 1. Smoothing also lowers the variance (by the sum of squared kernel weights), which
    the rescaling restores, so the field has the same noise POWER as white noise of that std but is concentrated
    at low spatial frequencies, where image structure lives.

    Parameters
    ----------
    shape : (H, W). std : target standard deviation (sample std of the returned field).
    smooth_sigma : Gaussian smoothing in pixels (cv2.GaussianBlur, reflected borders). rng : numpy Generator.

    Returns (H, W) float64 array with mean ~0 and sample std = std.
    """
    field = cv2.GaussianBlur(rng.standard_normal(shape), (0, 0), smooth_sigma, borderType=cv2.BORDER_REFLECT)
    return field / field.std() * std


def variance_by_brightness(residual, brightness, n_bins=4):
    """Noise variance of `residual` within equal-count brightness bins (darkest to brightest).

    Shot noise makes the variance of a pixel grow in proportion to its brightness, so a flat white-noise
    model (the same variance everywhere) is wrong for a real frame. Pixels are binned by `brightness`
    (e.g. the clean image) into `n_bins` bins with equal pixel counts.

    Returns (mean_brightness, variance), each an (n_bins,) array.
    """
    order = np.argsort(brightness.ravel())
    chunks = np.array_split(order, n_bins)
    res, br = residual.ravel(), brightness.ravel()
    return (np.array([br[c].mean() for c in chunks]), np.array([res[c].var(ddof=1) for c in chunks]))


def leave_one_out_mean(average, frame, n_frames):
    """Mean of the other n_frames - 1 frames, from the mean of all n_frames and the left-out frame.

    Math: average = (frame + sum of the others) / N, so sum of the others = N average - frame and
        leave_one_out = (N average - frame) / (N - 1).
    No pass over the burst is needed. Scoring a frame against this reference removes the noise the frame
    shares with the full average (weight 1/N): with white noise of std s per frame, the residual of the frame
    against the full average has variance s^2 (1 - 1/N), against the leave-one-out mean s^2 N / (N - 1),
    so the PSNR against the independent reference is LOWER by 20 log10(N / (N - 1)) dB (0.45 dB for N = 20).
    """
    return (n_frames * np.asarray(average, np.float64) - np.asarray(frame, np.float64)) / (n_frames - 1)


# ---------------------------------------------------------------------------
# Project 2, Part 0: a full-color burst average for the demosaicing ground truth
# ---------------------------------------------------------------------------
# Prof. James McNames' Project 2 assignment ("Where ground truth comes from") asks for the 2x2
# quarter-resolution reference to be built "from the averaged burst, not from a single frame".
# Averaging the four Bayer planes separately gives exactly the R, G1, G2, B values that the 
# 2x2 construction needs, with no full-resolution intermediate:
# a scene translation of (dx, dy) plane pixels moves every plane by the same (dx, dy) on its
# own half-resolution grid, so one shift, measured on G1, aligns all four.
# Attribution: averaging aligned frames per Professor James McNames' HW7 assignment; the 2x2
# reference per his Project 2 page and 07_build_an_isp.ipynb (via my_library.demosaic).

RGGB_PLANES = ("R", "G1", "G2", "B")


def rggb_planes(mosaic_rggb):
    """Split an RGGB mosaic into its four sub-sampled color planes.

        R  = m[0::2, 0::2]    G1 = m[0::2, 1::2]
        G2 = m[1::2, 0::2]    B  = m[1::2, 1::2]

    Parameters
    ----------
    mosaic_rggb : 2-D array with even height and width, RGGB (from dm.align_to_rggb).

    Returns
    -------
    array (4, H/2, W/2) in RGGB_PLANES order, same dtype as the input.
    """
    m = np.asarray(mosaic_rggb)
    if m.shape[0] % 2 or m.shape[1] % 2:
        raise ValueError(f"mosaic must have even height and width, got {m.shape}")
    return np.stack([m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2]])


def planes_to_rgb(planes):
    """Four RGGB planes -> the quarter-resolution RGB reference, nothing interpolated.

        rgb[i, j] = ( R[i, j],  (G1[i, j] + G2[i, j]) / 2,  B[i, j] )

    Identical to ll.quarter_rgb on the mosaic the planes came from (tested).

    Parameters
    ----------
    planes : array (4, h, w), RGGB_PLANES order.

    Returns
    -------
    float64 array (h, w, 3), channel order R, G, B.
    """
    p = np.asarray(planes, np.float64)
    return np.stack([p[0], (p[1] + p[2]) / 2, p[3]], axis=-1)


def cosite_reference(rgb, pad=32):
    """The 2x2 reference with R and B moved to the block center, where G already sits (review R3).

    In the 2x2 construction R comes from the block's top-left site and B from its bottom-right,
    while G is the mean of the other two, centered. In reference pixels (one per block) R sits
    at (-1/4, -1/4) and B at (+1/4, +1/4) from the center, so the channels are half a pixel
    apart and every edge carries a color-difference step: what MHC's correction assumes away.
    Here R is resampled at +1/4 and B at -1/4 with a Fourier shift (exact for band-limited
    content, and all-pass, so white noise keeps its variance). Edges are reflect-padded by
    `pad` first to limit wrap-around ringing. G's two-tap diagonal blur is left as it is.

    Parameters
    ----------
    rgb : float array (H, W, 3), the 2x2 reference (planes_to_rgb).
    pad : int, reflect padding in pixels.

    Returns
    -------
    float64 array (H, W, 3).
    """
    x = np.asarray(rgb, np.float64)
    out = x.copy()
    for c, s in ((0, -0.25), (2, 0.25)):     # value at i + 1/4 for R: content moves by -1/4
        p = np.pad(x[..., c], pad, mode="reflect")
        shifted = np.fft.ifft2(fourier_shift(np.fft.fft2(p), (s, s))).real
        out[..., c] = shifted[pad:-pad, pad:-pad]
    return out


def mosaic_to_rggb_planes(mosaic_dn, pattern, black_level, saturation):
    """A raw mosaic in DN -> its four color planes in linear light, unclipped.

    The mosaic is first cropped to RGGB (dm.align_to_rggb), so a BGGR mosaic loses one row and
    one column, then converted to linear light x = (DN - black) / (saturation - black)
    (ll.raw_to_linear_light) and split (rggb_planes). Not clipped: the planes are about to be
    averaged, and clipping the noise below black would bias dark pixels upward.

    Parameters
    ----------
    mosaic_dn : 2-D array, raw digital numbers.
    pattern : str, the mosaic's CFA tile, e.g. "BGGR" (dm.cfa_pattern) or "RGGB".
    black_level, saturation : float, DN (measured in Project 1, not the file tags).

    Returns
    -------
    float32 array (4, h, w), RGGB_PLANES order.
    """
    if np.ndim(black_level) or np.ndim(saturation):
        raise ValueError("mosaic_to_rggb_planes takes ONE black level and saturation: they are applied to the "
                         "whole mosaic before it is split, so per-channel values would broadcast it into copies. "
                         "For a per-channel black level use load_rggb_planes_dn and subtract per plane "
                         "(isp.subtract_black).")
    mosaic = dm.align_to_rggb(np.asarray(mosaic_dn), dm.rggb_offset(pattern))
    lin = ll.raw_to_linear_light(mosaic, black_level, saturation, clip=False)
    return rggb_planes(lin).astype(np.float32)


def load_rggb_planes_dn(path):
    """One raw file -> its four color planes as raw digital numbers (uint16), RGGB order.

    The same crop and plane layout as load_rggb_planes, with nothing subtracted or scaled:
    the input of the Part A pipeline, whose first stage is the black level.

    Returns
    -------
    planes : uint16 array (4, h, w).
    pattern : str, the file's own CFA pattern.
    """
    with rawpy.imread(str(path)) as raw:
        pattern = dm.cfa_pattern(raw)
        planes = rggb_planes(dm.align_to_rggb(raw.raw_image_visible, dm.rggb_offset(pattern))).copy()
    return planes, pattern


def planes_to_mosaic(planes):
    """Inverse of rggb_planes: interleave (4, h, w) R, G1, G2, B planes into an RGGB (2h, 2w) mosaic."""
    p = np.asarray(planes)
    _, h, w = p.shape
    m = np.empty((2 * h, 2 * w), p.dtype)
    m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2] = p
    return m


def load_rggb_planes(path, black_level, saturation):
    """One raw file -> its four color planes in linear light, unclipped (mosaic_to_rggb_planes).

    Parameters
    ----------
    path : path-like raw file.
    black_level, saturation : float, DN (measured in Project 1, not the file tags).

    Returns
    -------
    planes : float32 array (4, h, w), RGGB_PLANES order.
    pattern : str, the file's own CFA pattern (e.g. "BGGR").
    """
    with rawpy.imread(str(path)) as raw:
        pattern = dm.cfa_pattern(raw)
        planes = mosaic_to_rggb_planes(raw.raw_image_visible, pattern, black_level, saturation)
    return planes, pattern


def average_burst_planes(frames, interpolation=cv2.INTER_LINEAR):
    """Align and average a burst of four-plane frames in one pass, keeping one frame in memory.

    For each frame k: measure its shift (dx_k, dy_k) against frame 0 on the G1 plane
    (estimate_shift, phase correlation), undo it on all four planes (undo_shift), and add the
    result to three running sums: all frames, even-numbered frames, odd-numbered frames.

        mean      = (1/N)   sum_k aligned_k
        mean_even = (1/N_e) sum_{k even} aligned_k,   mean_odd likewise

    With independent noise of variance s^2 per frame, var(mean) = s^2 / N. The two half means
    are independent of each other, so their difference measures the noise left in `mean`
    without any scene content (see half_split_sigma).

    Parameters
    ----------
    frames : iterable of float arrays (4, h, w), e.g. a generator over load_rggb_planes, so the
        whole burst never sits in memory. At least two frames.
    interpolation : cv2 flag for undo_shift, or FOURIER (all-pass: the mean is not blurred).

    Returns
    -------
    dict with
        "mean", "mean_even", "mean_odd" : float64 (4, h, w)
        "first" : float32 (4, h, w), frame 0 as loaded (the single-frame comparison)
        "n", "n_even", "n_odd" : int
        "shifts" : (N, 2) (dx, dy) per frame in plane pixels, row 0 = (0, 0)
        "responses" : (N,) phase-correlation peaks, row 0 = NaN
    """
    acc = acc_even = acc_odd = first = None
    shifts, responses = [], []
    for k, planes in enumerate(frames):
        planes = np.asarray(planes, np.float32)
        if first is None:
            first = planes.copy()
            acc, acc_even, acc_odd = (np.zeros(planes.shape, np.float64) for _ in range(3))
            dx = dy = 0.0
            responses.append(np.nan)
            aligned = planes
        else:
            dx, dy, resp = estimate_shift(first[1], planes[1])
            responses.append(resp)
            aligned = np.stack([undo_shift(p, dx, dy, interpolation) for p in planes])
        shifts.append((dx, dy))
        acc += aligned
        (acc_even if k % 2 == 0 else acc_odd)[...] += aligned
    n = len(shifts)
    if n < 2:
        raise ValueError("need at least two frames to average a burst")
    n_even, n_odd = (n + 1) // 2, n // 2
    return {"mean": acc / n, "mean_even": acc_even / n_even, "mean_odd": acc_odd / n_odd,
            "first": first, "n": n, "n_even": n_even, "n_odd": n_odd,
            "shifts": np.asarray(shifts, float), "responses": np.asarray(responses, float)}


def half_split_sigma(mean_a, mean_b, n_a, n_b):
    """Noise standard deviation left in the mean of all n_a + n_b frames, from two half means.

    Math: with per-frame noise variance s^2, independent between frames,
        d = mean_a - mean_b           has   var(d)     = s^2 (1/n_a + 1/n_b)   (scene cancels)
        mean of all N = n_a + n_b     has   var(mean)  = s^2 / N
    so  sigma_mean = sigma_d / sqrt(N (1/n_a + 1/n_b)),  = sigma_d / 2 when n_a = n_b.

    Both a classical (std) and a robust (MAD) estimate of sigma_d are returned
    (std_and_mad_sigma). They agree for pure Gaussian noise; std > mad means a few large
    differences, e.g. residual misalignment at edges. The std is the one that adds to an MSE.

    Parameters
    ----------
    mean_a, mean_b : arrays of the same shape (any: planes or RGB), the two half means.
    n_a, n_b : int, frames in each half.

    Returns
    -------
    (sigma_std, sigma_mad) : floats, in the units of the inputs.
    """
    d = np.asarray(mean_a, np.float64) - np.asarray(mean_b, np.float64)
    scale = np.sqrt((n_a + n_b) * (1 / n_a + 1 / n_b))
    s_std, s_mad = std_and_mad_sigma(d)
    return s_std / scale, s_mad / scale


def noise_model_from_burst(single, loo_mean, n, n_bins=24, max_signal=0.9, b_fixed=None, b_sd=0.0):
    """Fit var(x) = a x + b from one frame and the mean of the OTHER frames of its burst.

    Math: d = single - loo_mean, where loo_mean averages the n - 1 other aligned frames, so the
    scene cancels and d is noise only (plus residual misalignment at edges):
        var(d) = s^2(x) + s^2(x) / (n - 1) = s^2(x) n / (n - 1)  ->  s^2 = var(d) (n - 1) / n.
    Pixels are binned by the quiet signal loo_mean (equal counts per bin, below max_signal so
    clipping does not squeeze the noise); in each bin s^2 is estimated robustly as
    (1.4826 MAD(d))^2 (edges barely move it); a straight line weighted by sqrt(count) / s^2
    gives a and b. Unlike dm.estimate_noise_model (one frame, neighbors cancel the scene) no
    spatial assumption is needed, so correlated noise between neighbors (Lightroom's processing)
    does not bias it. Linear units, before any gain: a = K / span and b = (K sigma_e / span)^2,
    so K = a span (DN/e-) and the read noise is sqrt(b) span / K electrons.

    Read-noise floor from dark frames (b_fixed). The intercept b is the variance at zero
    signal, extrapolated from bins that start well above black: on a lit scene b is ~1% of the
    darkest bin's variance, so a free fit can't resolve it (it comes out negative at some ISOs).
    Given b from dark frames at the same ISO (calibration.read_noise_floor), only the slope is
    fitted, through (0, b): with weights w_i = sqrt(count_i) / s_i^2 as above,
        a = sum w^2 x (y - b) / sum w^2 x^2,
        var(a) = s_r^2 / sum w^2 x^2 + (sum w^2 x / sum w^2 x^2)^2 b_sd^2,
    s_r^2 = sum w^2 (y - b - a x)^2 / (m - 1) over the m bins (the scatter, as np.polyfit
    scales its covariance), the second term carrying b's own uncertainty into a;
    cov(a, b) = -(sum w^2 x / sum w^2 x^2) b_sd^2.

    Parameters
    ----------
    single, loo_mean : arrays of the same shape (e.g. (4, h, w) planes), linear light.
    n : int (or float, an effective count), number of frames in the burst (single + the n - 1
        in loo_mean).
    b_fixed, b_sd : the read-noise floor in linear units and its standard error, or None to fit
        b freely.

    Returns
    -------
    dict with a, b, a_sd, b_sd, cov_ab (fit covariance), b_fixed (bool) and table
    (pandas.DataFrame: signal, variance, count per bin).
    """
    s, d = np.asarray(loo_mean, float).ravel(), (np.asarray(single, float) - np.asarray(loo_mean, float)).ravel()
    keep = (s < max_signal) & (s > -0.01)
    s, d = s[keep], d[keep]
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        dk = d[idx == k]
        if dk.size < 100:
            continue
        mad = np.median(np.abs(dk - np.median(dk)))
        rows.append({"signal": float(s[idx == k].mean()),
                     "variance": float((1.4826 * mad) ** 2 * (n - 1) / n), "count": int(dk.size)})
    t = pd.DataFrame(rows)
    w2 = t["count"].to_numpy(float) / np.maximum(t["variance"].to_numpy(float), 1e-30) ** 2
    x, y = t["signal"].to_numpy(float), t["variance"].to_numpy(float)
    if b_fixed is not None:
        sxx, sx = np.sum(w2 * x * x), np.sum(w2 * x)
        a = float(np.sum(w2 * x * (y - b_fixed)) / sxx)
        s_r2 = float(np.sum(w2 * (y - b_fixed - a * x) ** 2) / max(len(x) - 1, 1))
        a_var = s_r2 / sxx + (sx / sxx) ** 2 * b_sd ** 2
        return {"a": a, "b": float(b_fixed), "a_sd": float(np.sqrt(a_var)), "b_sd": float(b_sd),
                "cov_ab": float(-(sx / sxx) * b_sd ** 2), "b_fixed": True, "table": t}
    (a, b), cov = np.polyfit(x, y, 1, w=np.sqrt(w2), cov=True)
    return {"a": float(a), "b": float(b), "a_sd": float(np.sqrt(cov[0, 0])), "b_sd": float(np.sqrt(cov[1, 1])),
            "cov_ab": float(cov[0, 1]), "b_fixed": False,
            "table": t}


def aligned_frames(frames, interpolation=cv2.INTER_LINEAR, keep_raw=False):
    """Every frame of a burst aligned to frame 0 and kept: what average_burst_planes sums.

    Same alignment as average_burst_planes (shift measured on the G1 plane against frame 0 by
    estimate_shift, undone on all four planes by undo_shift), but the aligned frames are
    returned, so any frame can be scored against the mean of the others. Meant for crops: a
    full-frame burst would need gigabytes.

    Parameters
    ----------
    frames : iterable of float arrays (4, h, w).
    interpolation : cv2 flag for undo_shift, or FOURIER (all-pass, review R17).
    keep_raw : also return the frames as loaded (unwarped). With bilinear interpolation every
        frame but 0 is low-passed (noise variance x ((1-fx)^2 + fx^2)((1-fy)^2 + fy^2), and the
        scene blurred alike); a noise measurement or a denoiser test needs the unwarped frame
        (review R1).

    Returns
    -------
    (stack, shifts) : float32 (N, 4, h, w) aligned frames; (N, 2) shifts (dx, dy), row 0 = (0, 0).
    With keep_raw: (stack, shifts, raw), raw float32 (N, 4, h, w) unwarped.
    """
    stack, shifts, raw, ref = [], [], [], None
    for planes in frames:
        planes = np.asarray(planes, np.float32)
        if keep_raw:
            raw.append(planes)
        if ref is None:
            ref, dx, dy = planes[1], 0.0, 0.0
            stack.append(planes)
        else:
            dx, dy, _ = estimate_shift(ref, planes[1])
            stack.append(np.stack([undo_shift(p, dx, dy, interpolation) for p in planes]))
        shifts.append((dx, dy))
    if keep_raw:
        return np.stack(stack), np.asarray(shifts, float), np.stack(raw)
    return np.stack(stack), np.asarray(shifts, float)


def resampled_noise_factor(shift_a, shift_b=(0.0, 0.0), interpolation=cv2.INTER_LINEAR):
    """Variance factor of white noise resampled bilinearly by -shift_a, then by +shift_b.

    A bilinear shift with fractional part f is the 2-tap kernel [1 - f, f] per axis; two in a
    row are the 3-tap convolution of their kernels, and white noise of variance s^2 leaves with
    s^2 * sum(kernel^2) per axis, the product over the two axes. One shift alone (shift_b = 0)
    gives ((1 - f)^2 + f^2) per axis: 1 at whole pixels, 0.5 at a half pixel. Used for the
    noise left in a leave-one-out mean that was aligned to frame 0 (undo_shift) and then moved
    onto frame k (shift_to_frame). A Fourier shift (interpolation=FOURIER) is all-pass: 1.

    Parameters
    ----------
    shift_a, shift_b : (dx, dy) in plane pixels.
    interpolation : as passed to undo_shift / shift_to_frame.

    Returns
    -------
    float in (0, 1].
    """
    if isinstance(interpolation, str) and interpolation == FOURIER:
        return 1.0
    out = 1.0
    for a, b in zip(shift_a, shift_b):
        fa, fb = float(a) % 1.0, float(-b) % 1.0
        out *= float(np.sum(np.convolve([1 - fa, fa], [1 - fb, fb]) ** 2))
    return out


def shift_to_frame(planes, dx, dy, interpolation=cv2.INTER_LINEAR):
    """Move an image on frame 0's grid onto frame k's grid: the inverse of undo_shift(dx, dy).

    estimate_shift reports frame k's content (dx, dy) right/down of frame 0's, and undo_shift
    moves it back; here the frame-0 image is moved forward by the same amount, so it lines up
    with the UNWARPED frame k. Used to bring a low-noise reference to a raw frame instead of
    resampling the raw frame (review R1). Same kernel and border as undo_shift (FOURIER:
    all-pass, so the reference is not blurred, review R17).

    Parameters
    ----------
    planes : float array (C, h, w) on frame 0's grid.
    dx, dy : frame k's shift from estimate_shift.

    Returns
    -------
    float32 array (C, h, w) on frame k's grid.
    """
    return np.stack([undo_shift(np.asarray(p, np.float32), -dx, -dy, interpolation) for p in planes])


def electrons_from_model(fit, span):
    """Conversion gain and read noise in electrons from a noise_model_from_burst fit, with errors.

    In linear units var = a x + b with a = K / span and b = (K r / span)^2, so
        K = a span (DN/e-),   r = sqrt(b) span / K = sqrt(b) / a (e-; span cancels).
    The uncertainty of r is first-order propagation WITH the slope-intercept covariance, the
    same formula as Project 1's photon-transfer fit (noise_measurement: read = sqrt(c) / K):
        dr/db = 1 / (2 sqrt(b) a),   dr/da = -sqrt(b) / a^2,
        s_r^2 = (dr/db)^2 s_b^2 + (dr/da)^2 s_a^2 + 2 (dr/db)(dr/da) cov(a, b).
    The covariance matters: a fitted slope and intercept are usually anti-correlated (a steeper
    line meets the axis lower), and with dr/db > 0 > dr/da that adds to the variance.

    Returns
    -------
    (K, K_sd, read_e, read_sd_e); read_e and read_sd_e are NaN when b <= 0 (no read-noise floor
    resolved).
    """
    a, b = fit["a"], fit["b"]
    K, K_sd = a * span, fit["a_sd"] * span
    if b <= 0:
        return K, K_sd, float("nan"), float("nan")
    d_db, d_da = 0.5 / (np.sqrt(b) * a), -np.sqrt(b) / a ** 2
    var = d_db ** 2 * fit["b_sd"] ** 2 + d_da ** 2 * fit["a_sd"] ** 2 + 2 * d_db * d_da * fit.get("cov_ab", 0.0)
    return K, K_sd, float(np.sqrt(b) / a), float(np.sqrt(max(var, 0.0)))
