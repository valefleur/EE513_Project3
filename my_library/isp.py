"""isp.py -- Project 2 Part A: the classical image signal processor, raw DN in, display sRGB out.

Data layout. The pipeline starts from the four RGGB Bayer planes in raw digital numbers,
shape (4, h, w) (burst.load_rggb_planes_dn), works on planes until demosaicing, then on
(2h, 2w, 3) RGB. Every stage is a plain function; run_pipeline chains them in a given order,
which is how the ablations move or remove one stage at a time.

Correct order (BASELINE):
    black       subtract the per-channel black level, divide by (saturation - black)
    defects     replace hot / stuck / dead pixels by the median of their same-color neighbors
    shading     divide each channel by its lens-shading map (per Bayer channel)
    wb          white balance gains per channel, BEFORE demosaicing (see white_balance_planes)
    denoise     non-local means on the four planes, after a variance-stabilizing transform
    demosaic    Malvar-He-Cutler (or bilinear), from scratch (my_library.demosaic, HW5)
    color       3 x 3 camera RGB -> linear sRGB (Project 1 matrix + Bradford D50 -> D65)
    tone        one exposure scale, then the sRGB transfer curve (psu.linear_to_srgb)
    sharpen     unsharp mask on the display image

Where denoising sits. The assignment lists denoising after demosaicing; here it runs on the
Bayer planes just before demosaicing, the place where the noise model is exact: every pixel
still holds one measured value with variance a*x + b (Poisson-Gaussian, Project 1), scaled by
the known gains applied so far. After demosaicing each RGB value mixes several pixels, the
noise is correlated between neighbors and channels, and no simple model holds; MHC also
amplifies noise (HW5), which the denoiser would then have to undo. Recorded as a decision.

Stage list and "correct order" follow Prof. James McNames' Project 2 assignment (Part A) and
his Lecture 7 ISP chain (psu_imaging.isp, make_figures_07.fig_order_matters, which this
module's ordering experiments extend to real data). Written with help from Claude (Anthropic).
"""
import time

import cv2
import numpy as np

import my_library.burst as bu
import my_library.demosaic as dm
import psu_imaging as psu

BASELINE = ("black", "defects", "shading", "wb", "denoise", "demosaic", "color", "tone", "sharpen")
SHARPEN_SIGMA = 1.0      # px, display image (full resolution)
SHARPEN_AMOUNT = 0.6     # the strength psu.preference_tune uses (Prof. McNames)
NLM_TEMPLATE, NLM_SEARCH = 7, 21          # OpenCV's recommended patch and search window
NLM_H = 2.0              # filter strength in units of the stabilized noise sd (see nlm_denoise_planes)
EXPOSURE_PERCENTILE, EXPOSURE_TARGET = 99.5, 0.90


# ---------------------------------------------------------------------------
# Raw-domain stages (planes)
# ---------------------------------------------------------------------------

def subtract_black(planes_dn, black, saturation):
    """Raw DN -> linear light, per channel: x = (DN - black_c) / (saturation - black_c).

    Saturation handling: values are capped at 1 (a pixel at or above the saturation level
    carries no information about how much brighter the scene was). Values below black are
    kept negative: the noise of a dark pixel is symmetric about its true value, and clipping
    it to 0 here would bias every dark region upward before denoising and averaging.

    Parameters
    ----------
    planes_dn : (4, h, w) raw DN.
    black : float or 4 values (R, G1, G2, B), DN.
    saturation : float, DN.

    Returns
    -------
    float32 (4, h, w).
    """
    b = np.broadcast_to(np.asarray(black, float), (4,)).reshape(4, 1, 1)
    return np.minimum((np.asarray(planes_dn, np.float32) - b) / (saturation - b), 1.0).astype(np.float32)


def scale_without_black(planes_dn, saturation):
    """The "black level removed" ablation: x = DN / saturation, the pedestal left in."""
    return (np.asarray(planes_dn, np.float32) / saturation).astype(np.float32)


def correct_defects(planes, defects):
    """Replace each listed pixel by the median of its 8 same-color neighbors that are not defects.

    Same-color neighbors are the 3 x 3 neighborhood of the pixel in its own plane (2 mosaic px
    away). Median, not mean, so one bright neighbor (a defect cluster) cannot leak in.

    Parameters
    ----------
    planes : (4, h, w) any units.
    defects : DataFrame with plane, row, col in these planes' coordinates (may be empty).

    Returns
    -------
    copy of planes with the defects replaced.
    """
    out = np.array(planes, copy=True)
    if defects is None or len(defects) == 0:
        return out
    bad = np.zeros(out.shape, bool)
    bad[defects["plane"].to_numpy(), defects["row"].to_numpy(), defects["col"].to_numpy()] = True
    _, h, w = out.shape
    for c, i, j in zip(defects["plane"], defects["row"], defects["col"]):
        r0, r1, c0, c1 = max(i - 1, 0), min(i + 2, h), max(j - 1, 0), min(j + 2, w)
        patch, ok = out[c, r0:r1, c0:c1], ~bad[c, r0:r1, c0:c1]
        if ok.any():
            out[c, i, j] = np.median(patch[ok])
    return out


def correct_shading(planes, shading):
    """Divide each channel by its relative-illumination map (calibration.shading_maps), 1 at the center."""
    return (planes / shading).astype(np.float32)


def white_balance_planes(planes, gains, cap=1.0):
    """Gains (R, G, B) on the Bayer planes, before demosaicing, capped (saturation handling).

    Why before demosaicing: MHC estimates a missing color from its neighbors PLUS a correction
    from the other channels' gradients (Malvar et al. assume the channels share edges with
    equal steps). On an unbalanced mosaic a neutral edge has a red step 1/2.7 the size of the
    green step, so the cross-channel correction adds green structure with the wrong amplitude
    to red and blue: colored fringes at every edge. Balancing first makes a neutral edge
    neutral in all channels, which is what the interpolation assumes. Bilinear does not mix
    channels, so for it the two orders agree except near clipping.
    Saturation handling: `cap` is where a saturated pixel of the least-amplified channel ends
    up after all gains so far (saturation_cap): 1 with white balance alone (green gain 1, the
    others above it), higher in the corners after shading correction. Capping every channel
    there makes clipped highlights neutral white instead of pink, because every channel then
    saturates together, without cutting off corner highlights that shading correction
    legitimately lifted above 1.
    """
    return np.minimum(planes * wb_gains4(gains), cap).astype(np.float32)


def wb_gains4(gains):
    """White balance gains (R, G, B) as (4, 1, 1) for the R, G1, G2, B planes."""
    g = np.asarray(gains, np.float32)
    return np.array([g[0], g[1], g[1], g[2]], np.float32).reshape(4, 1, 1)


def white_balance_rgb(rgb, gains, cap=1.0):
    """The same gains on a demosaiced image (the "swapped" ablation), capped likewise."""
    return np.minimum(rgb * np.asarray(gains, float), cap).astype(np.float32)


def saturation_cap(gain):
    """Per-position clip level: min over the four channels of the gain applied since raw.

    A raw value at saturation (1.0) becomes gain_c(p) in channel c; the smallest of these is
    the level up to which every channel can still be trusted at position p.

    Parameters
    ----------
    gain : (4, 1, 1) or (4, h, w).

    Returns
    -------
    (h, w) array, or a (1, 1) array for uniform gains.
    """
    return np.min(np.asarray(gain, np.float32), axis=0)


def unsharp(img, sigma, amount, clip=(0.0, 1.0)):
    """Unsharp mask: y = x + amount * (x - G_sigma * x), per channel or plane.

    A linear filter that passes constants unchanged, so on raw DN it commutes with black-level
    subtraction (only clipping differs). Planes (4, h, w) are filtered one by one, so colors
    are never mixed; images (h, w, 3) channel by channel.
    """
    x = np.asarray(img, np.float32)
    if x.ndim == 3 and x.shape[0] == 4:
        blur = np.stack([cv2.GaussianBlur(p, (0, 0), sigma) for p in x])
    else:
        blur = cv2.GaussianBlur(x, (0, 0), sigma)
    y = x + amount * (x - blur)
    return np.clip(y, *clip) if clip is not None else y


# ---------------------------------------------------------------------------
# Non-local means with a variance-stabilizing transform
# ---------------------------------------------------------------------------

def vst_forward(x, a, b):
    """Generalized Anscombe transform: noise var a*x + b -> about 1.

    f(x) = (2 / a) sqrt(a x + 3a^2/8 + b) (Starck, Murtagh & Bijaoui 1998; Makitalo & Foi 2013).
    Derivation: for var(x) = a x + b, f'(x)^2 var(x) = 1 requires f'(x) = 1 / sqrt(a x + b),
    whose integral is (2/a) sqrt(a x + b); the 3a^2/8 makes the Poisson case unbiased to first
    order. a and b may be arrays (per-pixel gains); the root's argument is floored at 0.
    """
    return (2.0 / a) * np.sqrt(np.maximum(a * x + 0.375 * a * a + b, 0.0))


def vst_inverse(f, a, b):
    """Algebraic inverse of vst_forward: x = ((a f / 2)^2 - 3a^2/8 - b) / a.

    Algebraic, not the exact unbiased inverse (Makitalo & Foi): its bias is of order a, i.e.
    below 0.1% of full scale except in the darkest few DN, which is small next to the noise.
    """
    return ((a * f / 2.0) ** 2 - 0.375 * a * a - b) / a


def nlm_denoise_planes(planes, a, b, gain=1.0, h=NLM_H, template=NLM_TEMPLATE, search=NLM_SEARCH):
    """Non-local means (Buades, Coll & Morel 2005) on the four Bayer planes as one 4-channel image.

    1. Noise model. The raw value x has var a*x + b (linear units, before any gain). After
       per-pixel gains g (shading, white balance) y = g x, so var(y) = (g a) y + g^2 b: the
       transform uses a' = g a and b' = g^2 b, and the noise is ~1 everywhere afterward.
    2. The stabilized planes are scaled by S into uint16 (so 1 noise sd = S counts, with the
       largest value at about 60000) and passed to OpenCV's fastNlMeansDenoising with NORM_L1,
       one filter strength h * S for all four channels: patch similarity is judged on all four
       colors together, so a pixel is averaged only with places that match in every channel.
    3. Back through the inverse transform and the gains.
    h = 2 (noise sd) was chosen on synthetic data with known truth, never on these images: a
    sweep over h = 1.25 ... 3 on textures of three scales with ISO-2000-like Poisson-Gaussian
    noise put the lowest RMSE at h = 2 to 2.25 (RMSE 0.47-0.76 of the noisy input); h = 1 did
    almost nothing with four channels in the patch distance, h = 3 over-smoothed. OpenCV's
    16-bit NLM was checked to be invariant to the count scale S (same result for S = 100 ...
    1500), so h is a property of the noise, not of the encoding. tests/test_isp.py repeats the
    comparison.

    Parameters
    ----------
    planes : float (4, h, w), linear light after the gains `gain`.
    a, b : floats, the noise model before gains (var = a x + b).
    gain : scalar or array broadcastable to planes, the gains applied since the raw values.

    Returns
    -------
    float32 (4, h, w).
    """
    g = np.broadcast_to(np.asarray(gain, np.float32), planes.shape)
    a2, b2 = a * g, b * g * g
    f = vst_forward(planes, a2, b2)
    scale = 60000.0 / max(float(f.max()), 1e-6)
    u16 = np.clip(np.round(f * scale), 0, 65535).astype(np.uint16)
    hwc = np.ascontiguousarray(np.moveaxis(u16, 0, -1))
    den = cv2.fastNlMeansDenoising(hwc, [float(h * scale)], templateWindowSize=template,
                                   searchWindowSize=search, normType=cv2.NORM_L1)
    f_hat = np.moveaxis(den, -1, 0).astype(np.float32) / scale
    return vst_inverse(f_hat, a2, b2).astype(np.float32)


# ---------------------------------------------------------------------------
# RGB stages
# ---------------------------------------------------------------------------

def demosaic_planes(planes, method="mhc"):
    """Four planes -> (2h, 2w, 3) linear RGB with this repo's from-scratch demosaicers (HW5)."""
    mosaic = bu.planes_to_mosaic(planes)
    return (dm.mhc_demosaic(mosaic) if method == "mhc" else dm.bilinear_demosaic(mosaic)).astype(np.float32)


def color_correct(rgb, A):
    """Linear camera RGB (balanced) -> linear sRGB: out = A @ rgb per pixel (calibration.camera_to_srgb)."""
    return (rgb @ np.asarray(A, np.float32).T).astype(np.float32)


def exposure_for(rgb_linear, percentile=EXPOSURE_PERCENTILE, target=EXPOSURE_TARGET):
    """One global exposure scale: the image's 99.5th-percentile luminance (Rec. 709 weights) -> 0.9.

    The scene-referred image has no "right" brightness, so the tone stage needs one number;
    a high percentile (not the maximum) keeps specular highlights from setting it.
    """
    y = rgb_linear @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return float(target / max(np.percentile(y, percentile), 1e-6))


def tone_curve(rgb_linear, exposure):
    """Exposure scale, clip to [0, 1], then the sRGB transfer curve (psu.linear_to_srgb)."""
    return psu.linear_to_srgb(np.clip(rgb_linear * exposure, 0.0, 1.0)).astype(np.float32)


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------

def run_pipeline(planes_dn, cal, order=BASELINE, demosaic="mhc", keep=False, before_stage=None, after_stage=None):
    """Run the stages in `order` on raw DN planes; return the display image and what happened.

    The data changes form along the way (raw DN planes -> linear planes -> linear RGB ->
    display RGB); each stage acts on whatever form it receives, which is what lets an ablation
    put a stage in the wrong place (shading on raw DN, white balance on RGB, sharpening on raw
    planes). Gains applied before "denoise" are tracked so the noise model stays right.

    Parameters
    ----------
    planes_dn : (4, h, w) raw DN.
    cal : dict with
        black (4,), saturation, defects (DataFrame, local coords), shading ((4, h, w) or None),
        wb_gains (3,), A (3 x 3 camera -> linear sRGB), noise (a, b) for denoising,
        denoiser (optional: f(planes, a, b, gain) -> planes; default nlm_denoise_planes),
        exposure (float, or None to set it from this image), sharpen (sigma, amount).
    order : sequence of stage names: BASELINE's, plus "black_off" (DN / saturation only) and
        "sharpen_raw" (unsharp mask on the raw planes, sigma halved to plane pixels).
    demosaic : "mhc" or "bilinear".
    keep : keep a copy of the data after every stage (for figures).
    before_stage, after_stage : optional callbacks, before_stage(stage) and
        after_stage(stage, data, seconds, exposure), around every stage (the --demo narration).
        They see the data but must not change it.

    Returns
    -------
    (display, info) : display (2h, 2w, 3) float32 in [0, 1]; info dict with exposure,
    times (stage -> seconds), stages (stage -> data, if keep).
    """
    x, gain = planes_dn, np.ones((4, 1, 1), np.float32)
    exposure, times, kept = cal.get("exposure"), {}, {}
    sigma, amount = cal.get("sharpen", (SHARPEN_SIGMA, SHARPEN_AMOUNT))
    for stage in order:
        if before_stage is not None:
            before_stage(stage)
        t0 = time.perf_counter()
        is_planes = x.ndim == 3 and x.shape[0] == 4
        match stage:
            case "black":
                x = subtract_black(x, cal["black"], cal["saturation"])
            case "black_off":
                x = scale_without_black(x, cal["saturation"])
            case "defects":
                x = correct_defects(x, cal.get("defects"))
            case "shading" if cal.get("shading") is not None:
                x = correct_shading(x, cal["shading"])
                gain = gain / cal["shading"]
            case "shading":
                pass                                # not calibrated yet: the stage is skipped
            case "wb" if is_planes:
                g4 = wb_gains4(cal["wb_gains"])
                x = white_balance_planes(x, cal["wb_gains"], saturation_cap(gain * g4))
                gain = gain * g4
            case "wb":                              # on RGB (the swapped ablation): cap map at full resolution
                cap = saturation_cap(gain * wb_gains4(cal["wb_gains"]))
                full = float(cap.ravel()[0]) if cap.size == 1 else np.repeat(np.repeat(cap, 2, 0), 2, 1)[..., None]
                x = white_balance_rgb(x, cal["wb_gains"], full)
            case "denoise":                         # NLM unless cal names another (Part B's learned model)
                a, b = cal["noise"]
                x = cal.get("denoiser", nlm_denoise_planes)(x, a, b, gain)
            case "demosaic":
                x = demosaic_planes(x, demosaic)
            case "color":
                x = color_correct(x, cal["A"])
            case "tone":
                exposure = exposure if exposure is not None else exposure_for(x)
                x = tone_curve(x, exposure)
            case "sharpen":
                x = unsharp(x, sigma, amount)
            case "sharpen_raw":
                x = unsharp(x, sigma / 2, amount, clip=None)
            case _:
                raise ValueError(f"unknown stage {stage!r}")
        times[stage] = time.perf_counter() - t0
        if after_stage is not None:
            after_stage(stage, x, times[stage], exposure)
        if keep:
            kept[stage] = np.array(x, copy=True)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f"order {order} did not end in an RGB image")
    return np.clip(x, 0, 1).astype(np.float32), {"exposure": exposure, "times": times, "stages": kept}


def without(order, *stages):
    """`order` with the named stages removed."""
    return tuple(s for s in order if s not in stages)


# The ablations: (stage, what was changed, order, demosaic). The first three are the ones the
# results file reports (chosen for this project); the rest put them in context.
ABLATIONS = [
    ("black level", "moved after defect correction and lens shading",
     ("defects", "shading", "black", "wb", "denoise", "demosaic", "color", "tone", "sharpen"), "mhc"),
    ("white balance", "swapped with demosaicing (gains applied to RGB after MHC)",
     ("black", "defects", "shading", "denoise", "demosaic", "wb", "color", "tone", "sharpen"), "mhc"),
    ("sharpening", "moved first, before black level (unsharp mask per Bayer plane on raw DN)",
     ("sharpen_raw", "black", "defects", "shading", "wb", "denoise", "demosaic", "color", "tone"), "mhc"),
    ("black level", "removed (DN / saturation, pedestal left in)",
     ("black_off",) + BASELINE[1:], "mhc"),
    ("demosaicing", "bilinear instead of Malvar-He-Cutler", BASELINE, "bilinear"),
    ("denoising (NLM)", "removed", without(BASELINE, "denoise"), "mhc"),
    ("lens shading", "removed", without(BASELINE, "shading"), "mhc"),
    ("defect correction", "removed", without(BASELINE, "defects"), "mhc"),
    ("sharpening", "removed", without(BASELINE, "sharpen"), "mhc"),
]
