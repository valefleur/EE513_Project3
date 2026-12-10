"""demosaic.py -- HW5 / Project 2: demosaicing and the reference to judge it against.

Part 1 (this file so far): build a ground truth that was never interpolated.

Reuses, rather than rewrites:
  my_library.linear_light.raw_to_linear_light   (HW4: black subtraction + normalization)
  my_library.linear_light.quarter_rgb           (HW4: 2x2 block -> one RGB pixel)
  psu_imaging.mosaic_rggb                       (Professor James McNames, psu_imaging.py)

The idea of testing against a known truth by re-mosaicing follows Professor McNames'
Lecture 7 demo notebook, 07_build_an_isp.ipynb (setup cell and section 2).
Written with help from Claude (Anthropic).
"""
import numpy as np
from scipy.ndimage import correlate

import psu_imaging as psu
import my_library.linear_light as ll

# After align_to_rggb() every mosaic in this module is RGGB, described the rawpy way:
# color_desc "RGBG" indexes as R=0, G=1, B=2, G=3, and raw_pattern holds those indices.
RGGB_PATTERN = np.array([[0, 1], [3, 2]])
RGGB_DESC = "RGBG"


def cfa_pattern(raw):
    """Read the color filter array (CFA) layout from an open rawpy object.

    rawpy stores the layout in two pieces: ``raw.color_desc`` names the colors
    (e.g. b"RGBG") and ``raw.raw_pattern`` is a 2x2 array of indices into that
    string, one per site of the repeating tile. Looking each index up gives the
    tile in reading order (top-left, top-right, bottom-left, bottom-right).

    Parameters
    ----------
    raw : rawpy.RawPy
        An open raw file.

    Returns
    -------
    str
        Four letters, e.g. "RGGB" or "BGGR".
    """
    desc = raw.color_desc.decode() if isinstance(raw.color_desc, bytes) else raw.color_desc
    return "".join(desc[i] for i in np.asarray(raw.raw_pattern).flatten())


def rggb_offset(pattern):
    """(row, col) offset that puts a red site at the top left of the mosaic.

    A Bayer tile repeats every 2 pixels in each direction, so dropping one row
    and/or one column slides the tile under the origin. The offset needed is
    just where "R" sits inside the tile:

        RGGB -> (0, 0)    GRBG -> (0, 1)    GBRG -> (1, 0)    BGGR -> (1, 1)

    Parameters
    ----------
    pattern : str
        Four-letter tile from cfa_pattern().

    Returns
    -------
    (int, int)
        Rows and columns to drop from the top and left edges.
    """
    assert sorted(pattern) == list("BGGR"), f"not a Bayer tile: {pattern!r}"
    return divmod(pattern.index("R"), 2)


def align_to_rggb(mosaic, offset):
    """Crop a Bayer mosaic so that it is RGGB with even height and width.

    Drops ``offset`` rows/columns from the top/left (which makes the top-left
    site red), then drops at most one row/column from the bottom/right so that
    every 2x2 tile is complete. No pixel value is changed; at most a one-pixel
    border is lost.

    Parameters
    ----------
    mosaic : 2-D array
        Raw Bayer data, any dtype.
    offset : (int, int)
        From rggb_offset().

    Returns
    -------
    2-D array (a view of the input), RGGB, even dimensions.
    """
    dr, dc = offset
    m = mosaic[dr:, dc:]
    h, w = (m.shape[0] // 2) * 2, (m.shape[1] // 2) * 2
    return m[:h, :w]


def reference_from_mosaic(mosaic_rggb_dn, black_level, saturation_level, clip=True):
    """Ground-truth RGB at quarter resolution. Nothing in it is interpolated.

    Two steps:

    1. Linear light:  x = (DN - black) / (saturation - black)
       0.0 is "no light", 1.0 is "pixel full".
    2. Binning: each 2x2 tile  [R  G1]  becomes ONE output pixel
                               [G2 B ]
           ref[i, j] = ( R,  (G1 + G2) / 2,  B )

    Every output pixel therefore holds three *measured* colors. The price is
    half the width and half the height (a quarter of the pixel count).

    Parameters
    ----------
    mosaic_rggb_dn : 2-D array
        RGGB mosaic in raw digital numbers, from align_to_rggb().
    black_level : float
        Sensor pedestal in DN.
    saturation_level : float
        DN at which the pixel clips (measured in HW4, not the declared white level).
    clip : bool
        Limit the result to [0, 1]. True here: the reference is used as an
        image, and PSNR later assumes a peak of 1.0.

    Returns
    -------
    float array, shape (H/2, W/2, 3), linear light, channel order R, G, B.
    """
    linear = ll.raw_to_linear_light(mosaic_rggb_dn, black_level, saturation_level, clip=clip)
    return ll.quarter_rgb(linear, RGGB_PATTERN, RGGB_DESC)


def mosaic_reference(reference):
    """Throw away two of the three colors at every pixel, in an RGGB layout.

    This simulates a Bayer sensor photographing the reference. Because we kept
    the reference, we know exactly what a perfect demosaicer should return.
    Thin wrapper around psu.mosaic_rggb (Professor James McNames).

    Parameters
    ----------
    reference : float array (H, W, 3)

    Returns
    -------
    float array (H, W): R at (even, even), G at (even, odd) and (odd, even),
    B at (odd, odd).
    """
    return psu.mosaic_rggb(reference)


def assert_round_trip(reference, mosaic):
    """Check that the mosaic's sampled sites still equal the reference, exactly.

    Mosaicing only *selects* values, so reading each site back must return the
    reference value bit for bit (np.array_equal, not np.allclose). A failure
    means the sampling grid and the reading grid disagree, i.e. a CFA phase bug.

    Parameters
    ----------
    reference : float array (H, W, 3)
    mosaic : float array (H, W), from mosaic_reference()

    Returns
    -------
    int : number of sites checked (H * W). Raises AssertionError on mismatch.
    """
    sites = {"R  (even row, even col)": (slice(0, None, 2), slice(0, None, 2), 0),
             "G1 (even row, odd col)":  (slice(0, None, 2), slice(1, None, 2), 1),
             "G2 (odd row, even col)":  (slice(1, None, 2), slice(0, None, 2), 1),
             "B  (odd row, odd col)":   (slice(1, None, 2), slice(1, None, 2), 2)}
    assert mosaic.shape == reference.shape[:2], "mosaic and reference sizes differ"
    for name, (rows, cols, ch) in sites.items():
        assert np.array_equal(mosaic[rows, cols], reference[rows, cols, ch]), \
            f"round trip failed at {name} sites"
    return mosaic.size


def display_rgb(linear_rgb, balance=False):
    """Linear RGB -> sRGB-encoded image for imshow. For LOOKING only, never for numbers.

    balance=True applies gray-world gains (scale R and B so their means match
    green) so the picture is not green. The reference itself is left untouched.
    """
    x = np.asarray(linear_rgb, dtype=float)
    if balance:
        means = x.reshape(-1, 3).mean(axis=0)
        x = x * (means[1] / means)
    return psu.linear_to_srgb(np.clip(x, 0, 1))



# Red and blue live on a square lattice (every other row AND column): the 2-D
# triangle (tent) filter, the outer product of the 1-D linear interpolator [1, 2, 1]/2.
K_RB = np.array([[1, 2, 1],
                 [2, 4, 2],
                 [1, 2, 1]], dtype=float) / 4.0
# Green lives on a checkerboard (quincunx) lattice: its nearest neighbors are the
# four up/down/left/right sites, so the tent becomes a diamond.
K_G = np.array([[0, 1, 0],
                [1, 4, 1],
                [0, 1, 0]], dtype=float) / 4.0


def rggb_masks(shape):
    """Boolean masks of where each color was MEASURED in an RGGB mosaic.

    Parameters
    ----------
    shape : (int, int)
        Mosaic height and width.

    Returns
    -------
    bool array (H, W, 3): [..., 0] True at R sites (even, even),
    [..., 1] at both G sites, [..., 2] at B sites (odd, odd).
    """
    m = np.zeros((*shape, 3), dtype=bool)
    m[0::2, 0::2, 0] = True # Red
    m[0::2, 1::2, 1] = True # Green (on red rows)
    m[1::2, 0::2, 1] = True # Green (on blue rows)
    m[1::2, 1::2, 2] = True # Blue
    return m


def normalized_interpolate(values, mask, kernel):
    """Weighted average of only the MEASURED neighbors (normalized convolution).

        est(x) = sum_k K(k) * M(x+k) * V(x+k)  /  sum_k K(k) * M(x+k)

    V holds the samples, M is 1 where a sample was measured and 0 elsewhere.
    Outside the frame both are zero-padded, so a border pixel divides by the
    weight of the neighbors that really exist rather than inventing any: no
    black border, no wrap, no reflection. In the interior of a Bayer mosaic
    the denominator is always 4, so this is exactly ordinary bilinear.

    Parameters
    ----------
    values : float array (H, W)   mosaic (only the masked sites are read)
    mask   : bool array (H, W)    True where this color was measured
    kernel : float array (3, 3)   K_RB or K_G

    Returns
    -------
    float array (H, W): measured values kept exactly, gaps filled.
    """
    m = mask.astype(float)
    num = correlate(values * m, kernel, mode="constant", cval=0.0)
    den = correlate(m, kernel, mode="constant", cval=0.0)
    est = num / den                       # den >= 1 everywhere for a 2x2-tiled mosaic
    return np.where(mask, values, est)    # measured sites returned bit for bit; others estimated


def bilinear_demosaic(mosaic):
    """Bilinear demosaic of an RGGB mosaic; each channel from its own neighbors only.

    Missing value at a site, by where you stand:
        R site : G = mean of 4 cross neighbors,  B = mean of 4 diagonals
        G1 site (red row) : R = mean(left, right),  B = mean(up, down)
        G2 site (blue row): R = mean(up, down),     B = mean(left, right)
        B site : G = mean of 4 cross neighbors,  R = mean of 4 diagonals
    At the frame border, the mean is over whichever of those neighbors exist.

    Frequency view: each color plane is a zero-stuffed (decimated) signal, and
    bilinear is a fixed low-pass (tent) filter on it. It blurs fine detail and
    smooths noise; it never looks at the other channels.

    Parameters
    ----------
    mosaic : float array (H, W), RGGB, linear light. Odd H or W is fine
        (the quarter-res reference from a 3022 x 4030 mosaic is 1511 x 2015).

    Returns
    -------
    float array (H, W, 3), channel order R, G, B.
    """
    mosaic = np.asarray(mosaic, dtype=float)
    masks = rggb_masks(mosaic.shape)
    kernels = (K_RB, K_G, K_RB)
    return np.stack([normalized_interpolate(mosaic, masks[..., c], kernels[c])
                     for c in range(3)], axis=-1)


def magnify(image, factor):
    """Enlarge an image by a whole-number factor, each pixel becoming a factor x factor block.

        out[factor*i + a, factor*j + b] = image[i, j]   for 0 <= a, b < factor

    Nearest-neighbor (zero-order hold) at an exact integer ratio: no new values
    are invented and every block is the same size, so one-pixel patterns such
    as zippering stay visible and uniform. For display only.

    Parameters
    ----------
    image : array (H, W) or (H, W, C).
    factor : int >= 1.

    Returns
    -------
    array (factor*H, factor*W[, C]), same dtype.
    """
    return np.repeat(np.repeat(np.asarray(image), factor, axis=0), factor, axis=1)


def find_straight_edges(rgb, size=48, max_tilt_deg=10.0, min_coherence=0.8, top=5,
                        single_edge=False, min_polarity=0.7):
    """Find windows whose edges are straight, parallel, and close to vertical or horizontal.

    Uses the structure tensor of the green channel, summed over each window:

        S = [[sum gx^2,  sum gx gy],      gx, gy = horizontal / vertical gradients
             [sum gx gy, sum gy^2 ]]

    Its eigenvectors give the window's dominant gradient direction, and
        coherence = (l1 - l2) / (l1 + l2)   (eigenvalues l1 >= l2)
    is near 1 when all the gradients are parallel and near 0 for texture or
    noise. The tensor uses squared gradients, so it cannot tell a dark-to-light
    edge from a light-to-dark one: one straight edge, a stripe (two parallel
    edges of opposite sign) and a set of parallel edges all score as coherent.
    The edge runs perpendicular to the gradient, so a gradient angle near 0 deg
    is a near-VERTICAL edge and near 90 deg a near-HORIZONTAL one.

    To tell those apart, polarity projects each gradient onto the dominant
    direction u and compares the signed with the unsigned sum:
        polarity = |sum (g . u)| / sum |g . u|
    It is near 1 for a single edge (every step goes the same way) and near 0
    for a stripe (the two edges cancel).

    Windows are ranked by edge strength (l1 + l2) among those that are
    coherent and within ``max_tilt_deg`` of either axis (and, if
    ``single_edge``, have polarity >= ``min_polarity``).

    Parameters
    ----------
    rgb : float array (H, W, 3), e.g. the reference.
    size : int, window side in pixels (windows overlap by half).
    max_tilt_deg : float, largest allowed angle between the edges and the axis.
    min_coherence : float, 0-1.
    top : int, how many candidates to return.
    single_edge : bool, keep only windows holding one edge (high polarity).
    min_polarity : float, 0-1, threshold used when ``single_edge`` is True.

    Returns
    -------
    list of dicts, strongest first: "row", "col" (window top-left),
    "center_row", "center_col" (gradient-energy-weighted center of the window,
    for centering a crop; for a stripe this falls between its two edges),
    "orientation" ("vertical" or "horizontal"), "tilt_deg" (edge angle from
    that axis; approximate, within 1-2 deg on test edges, and its sign
    follows the rows-increase-downward image convention), "coherence",
    "polarity", "single_edge" (polarity >=
    min_polarity), "strength".
    """
    g = np.asarray(rgb, float)[..., 1]
    gy, gx = np.gradient(g)
    step = size // 2
    found = []
    for r in range(0, g.shape[0] - size + 1, step):
        for c in range(0, g.shape[1] - size + 1, step):
            sl = (slice(r, r + size), slice(c, c + size))
            sxx, syy, sxy = (gx[sl] ** 2).sum(), (gy[sl] ** 2).sum(), (gx[sl] * gy[sl]).sum()
            strength = sxx + syy
            if strength == 0:
                continue
            coherence = np.hypot(sxx - syy, 2 * sxy) / strength
            grad_angle = np.degrees(0.5 * np.arctan2(2 * sxy, sxx - syy))   # -90..90
            if abs(grad_angle) <= max_tilt_deg:
                orientation, tilt = "vertical", grad_angle
            elif abs(grad_angle) >= 90 - max_tilt_deg:
                orientation, tilt = "horizontal", np.sign(grad_angle) * (90 - abs(grad_angle))
            else:
                continue
            theta = np.radians(grad_angle)
            proj = gx[sl] * np.cos(theta) + gy[sl] * np.sin(theta)
            polarity = abs(proj.sum()) / max(np.abs(proj).sum(), 1e-30)
            if single_edge and polarity < min_polarity:
                continue
            if coherence >= min_coherence:
                energy = gx[sl] ** 2 + gy[sl] ** 2
                rr, cc = np.mgrid[r:r + size, c:c + size]
                found.append({"row": r, "col": c,
                              "center_row": int(round((rr * energy).sum() / strength)),
                              "center_col": int(round((cc * energy).sum() / strength)),
                              "orientation": orientation,
                              "tilt_deg": float(tilt), "coherence": float(coherence),
                              "polarity": float(polarity),
                              "single_edge": bool(polarity >= min_polarity),
                              "strength": float(strength)})
    found.sort(key=lambda d: d["strength"], reverse=True)
    return found[:top]


def busiest_crop(rgb, size=96):
    """(row, col) of the size x size window with the most green-channel detail.

    Uses the standard deviation of tile means of the gradient magnitude, a cheap
    "where are the edges" finder, so figures show a region where demosaicing matters.
    """
    g = rgb[..., 1]
    grad = np.hypot(*np.gradient(g))
    h, w = (g.shape[0] // size) * size, (g.shape[1] // size) * size
    tiles = grad[:h, :w].reshape(h // size, size, w // size, size).mean(axis=(1, 3))
    i, j = np.unravel_index(np.argmax(tiles), tiles.shape)
    return i * size, j * size

# ---------------------------------------------------------------------------
# Item 5: Malvar-He-Cutler (MHC) gradient-corrected linear demosaicing
#   H. S. Malvar, L.-W. He, R. Cutler, "High-quality linear interpolation for
#   demosaicing of Bayer-patterned color images," Proc. IEEE ICASSP, 2004.
# ---------------------------------------------------------------------------
# Every MHC kernel is   (bilinear kernel)  +  gain * (correction kernel).
# The correction kernels read ONLY the channel measured at the center pixel
# (all their taps land on same-color sites), so each one is a high-pass
# "how much does this pixel stand out from its same-color neighbors" detector.
# Each sums to zero: on flat regions the correction vanishes.

# Measured channel is R or B, spacing 2: center minus mean of the 4 at distance 2.
LAP_RB = np.array([[0,     0, -1/4, 0,     0],
                   [0,     0,  0,   0,     0],
                   [-1/4,  0,  1,   0, -1/4],
                   [0,     0,  0,   0,     0],
                   [0,     0, -1/4, 0,     0]])
# Measured channel is G, and the missing color's neighbors are LEFT/RIGHT.
# Green sits on a checkerboard, so its nearest same-color neighbors are the
# diagonals; the shape (weaker, positive vertical taps) is from the paper.
LAP_G_ROW = np.array([[0,    0,   1/10, 0,    0],
                      [0,   -1/5, 0,   -1/5,  0],
                      [-1/5, 0,   1,    0,   -1/5],
                      [0,   -1/5, 0,   -1/5,  0],
                      [0,    0,   1/10, 0,    0]])
LAP_G_COL = LAP_G_ROW.T          # same, when the missing color's neighbors are UP/DOWN

MHC_ALPHA = 1 / 2   # G at an R or B site
MHC_BETA  = 5 / 8   # R or B at a G site
MHC_GAMMA = 3 / 4   # R at a B site, B at an R site


def rggb_site_masks(shape):
    """Boolean masks of the four RGGB site types (G1 and G2 kept separate).

    G1 is green on a red row (red neighbors left/right, blue up/down);
    G2 is green on a blue row (blue neighbors left/right, red up/down).
    MHC needs the distinction; bilinear does not.

    Returns
    -------
    dict str -> bool array (H, W), keys "R", "G1", "G2", "B".
    """
    keys = {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)}
    out = {}
    for k, (r, c) in keys.items():
        m = np.zeros(shape, dtype=bool)
        m[r::2, c::2] = True
        out[k] = m
    return out


def mhc_correction_planes(mosaic, border=2):
    """The three gain-scaled correction images MHC adds on top of bilinear.

    Each is a convolution of the WHOLE mosaic with one correction kernel. It
    is only meaningful at the sites where it gets used (where every tap lands
    on the center's own color), and the caller selects those sites with fixed
    masks, so nothing here depends on the data.

    The 5x5 kernels need 2 pixels of context. Within ``border`` pixels of the
    frame edge the correction is set to 0, i.e. MHC falls back to the
    border-safe bilinear there, rather than inventing pixels outside the frame.

    Parameters
    ----------
    mosaic : float array (H, W), RGGB.
    border : int, width of the bilinear-only frame (2 for 5x5 kernels).

    Returns
    -------
    dict with "rb" (alpha * LAP_RB), "row" (beta * LAP_G_ROW),
    "col" (beta * LAP_G_COL), "diag" (gamma * LAP_RB), each float (H, W).
    """
    planes = {
        "rb":   MHC_ALPHA * correlate(mosaic, LAP_RB, mode="constant"),
        "row":  MHC_BETA * correlate(mosaic, LAP_G_ROW, mode="constant"),
        "col":  MHC_BETA * correlate(mosaic, LAP_G_COL, mode="constant"),
        "diag": MHC_GAMMA * correlate(mosaic, LAP_RB, mode="constant"),
    }
    if border:
        inner = np.zeros(mosaic.shape, dtype=bool)
        inner[border:-border, border:-border] = True
        for k in planes:
            planes[k] = np.where(inner, planes[k], 0.0)
    return planes


def mhc_demosaic(mosaic, border=2, clip=False):
    """Malvar-He-Cutler demosaic: bilinear plus a scaled Laplacian of the measured channel.

    Idea: within a few pixels, the DIFFERENCE between color channels (e.g. R - G)
    changes slowly, while each channel's fine detail is shared, since edges and
    texture are mostly brightness. So the amount by which the measured channel
    stands out from its own neighbors (its Laplacian, a high-pass) is a good
    guess for how much the missing channel stands out too:

        est_missing = bilinear_missing + gain * Laplacian(measured channel)

    The eight cases (missing color, at which site) -> correction used:
        G at R  : alpha * LAP_RB          G at B  : alpha * LAP_RB
        R at G1 : beta  * LAP_G_ROW       R at G2 : beta  * LAP_G_COL
        B at G2 : beta  * LAP_G_ROW       B at G1 : beta  * LAP_G_COL
        R at B  : gamma * LAP_RB          B at R  : gamma * LAP_RB
    with alpha = 1/2, beta = 5/8, gamma = 3/4 (fitted by the authors on the
    Kodak image set, then rounded to multiples of 1/8 for cheap hardware).

    Implementation: 3 bilinear convolutions + 4 correction convolutions, then
    a fixed selection by site type. No branching on pixel values, which is why
    it costs no more than one fixed linear filter per output channel.

    Parameters
    ----------
    mosaic : float array (H, W), RGGB, linear light.
    border : int, frame width that falls back to bilinear (see mhc_correction_planes).
    clip : bool, default False. The negative taps overshoot past strong edges and
        next to clipped highlights, so outputs can fall outside [0, 1]. False keeps
        the overshoot, which is what later linear stages (color matrix, denoise)
        should see; clip once at display/encode time. True clips to [0, 1], matching
        the Lecture 7 reference mhc_demosaic in make_figures_07.py.

    Returns
    -------
    float array (H, W, 3), R, G, B; in [0, 1] only if clip=True.
    """
    mosaic = np.asarray(mosaic, dtype=float)
    base = bilinear_demosaic(mosaic)
    s = rggb_site_masks(mosaic.shape)
    c = mhc_correction_planes(mosaic, border)

    zero = np.zeros(mosaic.shape)
    r_corr = np.where(s["G1"], c["row"], zero) + np.where(s["G2"], c["col"], zero) \
        + np.where(s["B"], c["diag"], zero)
    g_corr = np.where(s["R"] | s["B"], c["rb"], zero)
    b_corr = np.where(s["G2"], c["row"], zero) + np.where(s["G1"], c["col"], zero) \
        + np.where(s["R"], c["diag"], zero)
    out = base + np.stack([r_corr, g_corr, b_corr], axis=-1)
    return np.clip(out, 0.0, 1.0) if clip else out


def _pad5(k3):
    """Embed a 3x3 kernel in the center of a 5x5."""
    k = np.zeros((5, 5))
    k[1:4, 1:4] = k3
    return k


def mhc_full_kernels():
    """The four complete MHC filters, assembled from the pieces mhc_demosaic() uses.

    Each is (bilinear taps on the missing channel) + gain * (correction on the
    measured channel), on one 5x5 grid. Built from the module constants rather
    than retyped, so what is printed is what runs.

        "G at R/B"           : bilinear cross        + alpha * LAP_RB
        "R/B at G, row"      : bilinear left/right   + beta  * LAP_G_ROW
        "R/B at G, column"   : bilinear up/down      + beta  * LAP_G_COL
                               (= "row" rotated 90 degrees)
        "R at B / B at R"    : bilinear 4 diagonals  + gamma * LAP_RB

    These four cover all eight cases: G at R and G at B share one filter,
    R at B and B at R share one, and the four "color at green" cases use the
    row filter or its rotation depending on which way the missing color's
    neighbors lie.

    Returns
    -------
    dict str -> float array (5, 5). Each sums to 1 (flat areas pass unchanged).
    """
    bil_cross = _pad5([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / 4
    bil_row = _pad5([[0, 0, 0], [1, 0, 1], [0, 0, 0]]) / 2
    bil_diag = _pad5([[1, 0, 1], [0, 0, 0], [1, 0, 1]]) / 4
    # The center tap belongs to the correction: bilinear has none, because the
    # missing color was not measured there.
    return {
        "G at R/B": bil_cross + MHC_ALPHA * LAP_RB,
        "R/B at G, row": bil_row + MHC_BETA * LAP_G_ROW,
        "R/B at G, column": bil_row.T + MHC_BETA * LAP_G_COL,
        "R at B / B at R": bil_diag + MHC_GAMMA * LAP_RB,
    }


def bilinear_full_kernels():
    """Bilinear's filters for the same four cases as mhc_full_kernels(), on 5x5 grids.

    Bilinear has no center tap and no correction: only the missing channel's own
    neighbors, each weighted equally. Keys match mhc_full_kernels() so the two
    can be compared case by case.

    Returns
    -------
    dict str -> float array (5, 5). Each sums to 1.
    """
    bil_cross = _pad5([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / 4
    bil_row = _pad5([[0, 0, 0], [1, 0, 1], [0, 0, 0]]) / 2
    bil_diag = _pad5([[1, 0, 1], [0, 0, 0], [1, 0, 1]]) / 4
    return {"G at R/B": bil_cross,
            "R/B at G, row": bil_row,
            "R/B at G, column": bil_row.T,
            "R at B / B at R": bil_diag}


def noise_gain(kernel):
    """White-noise power gain of a linear filter: the sum of its squared weights.

    For out = sum_i w_i x_i with independent noise of variance sigma^2 in every
    x_i, var(out) = sigma^2 * sum_i w_i^2. Equivalently (Parseval), the average
    of |H(omega)|^2 over all frequencies. Weights of either sign add, so the
    negative Laplacian taps in MHC add noise power rather than cancelling it.

    Parameters
    ----------
    kernel : array, any shape.

    Returns
    -------
    float, the factor multiplying the input noise variance.
    """
    return float(np.sum(np.asarray(kernel, float) ** 2))


def expected_noise_mse(kernels, sigma, reference_noise=True):
    """Predicted noise-only MSE of a demosaicer, per output value, for white noise of std `sigma`.

    Setup: every sample of the reference carries independent noise of variance sigma^2, and the
    mosaic is sampled from that same reference. Per 2 x 2 Bayer block there are 12 output values:
      * 4 are measured sites, returned exactly, so their error is 0;
      * 8 are missing and are interpolated from neighbors as sum_i w_i x_i.
    At a missing value the error is sum_i w_i n_i - n_site. The first term has variance
    sigma^2 * sum_i w_i^2 (noise_gain). The second, the reference's own noise at that site, is
    error for ANY method, because no interpolation can predict it, and is independent of the
    neighbors, so it adds sigma^2 (drop it with reference_noise=False to see what the squared
    weights alone say). The four kernels each cover two of the eight missing cases, so
        MSE = sigma^2 * (8 / 12) * mean over kernels of (noise_gain + 1).
    Attribution: the sum-of-squared-weights idea is Professor James McNames' (HW5 item 16); the
    zero error at measured sites and the reference-noise term come from his feedback on it.

    Parameters
    ----------
    kernels : dict name -> kernel, the four filters (bilinear_full_kernels / mhc_full_kernels).
    sigma : noise standard deviation per sample. reference_noise : include the reference's own noise.

    Returns
    -------
    float, expected mean squared error per output value (all three channels).
    """
    extra = 1.0 if reference_noise else 0.0
    return float(sigma ** 2 * (8 / 12) * np.mean([noise_gain(k) + extra for k in kernels.values()]))


def noise_mse_ratio(kernels_a, kernels_b, reference_noise=True):
    """Ratio of the expected noise-only MSE of method a to that of method b (sigma cancels).

    With the measured sites and the reference noise included, MHC / bilinear is about 1.36
    (1.35 dB), far below the 2.3x that the missing-site gains alone suggest: PSNR averages over
    all values, measured ones have no error, and the reference noise is a floor for both.
    """
    return expected_noise_mse(kernels_a, 1.0, reference_noise) / expected_noise_mse(kernels_b, 1.0, reference_noise)


def ring_mse(psnr_whole, psnr_middle, shape, margin, peak=1.0):
    """MSE inside the frame's outer ring, recovered from a whole-frame and a middle-only PSNR.

    MSE = peak^2 10^(-PSNR/10). The whole frame has H W pixels, the middle (H - 2m)(W - 2m), and
    mean-squared errors average by pixel count, so
        ring_MSE = (H W MSE_whole - (H - 2m)(W - 2m) MSE_middle) / (H W - (H - 2m)(W - 2m)).
    Returns (ring_mse, middle_mse, ring_fraction_of_pixels): no second pass over the image.
    """
    h, w = shape[:2]
    mid = (h - 2 * margin) * (w - 2 * margin)
    whole = h * w
    mse_whole, mse_mid = (peak ** 2 * 10 ** (-p / 10) for p in (psnr_whole, psnr_middle))
    return float((whole * mse_whole - mid * mse_mid) / (whole - mid)), float(mse_mid), float((whole - mid) / whole)


def compare_demosaic(mine, theirs, border=2):
    """Largest absolute difference between two demosaiced images, overall and in the interior.

    Demosaicers usually agree in the interior and differ only in how they treat
    the frame edge, so the two numbers separate "the algorithm differs" from
    "the border rule differs".

    Parameters
    ----------
    mine, theirs : float arrays (H, W, 3), same shape.
    border : int, width of the frame excluded from the interior figure
        (2 for 5x5 MHC kernels).

    Returns
    -------
    dict with
        "max_all"      : max |mine - theirs| over the whole image
        "where"        : (row, col, channel) of that maximum
        "in_border"    : True if that maximum lies within ``border`` of the edge
        "max_interior" : max |mine - theirs| with the border frame excluded
    """
    d = np.abs(np.asarray(mine, float) - np.asarray(theirs, float))
    where = np.unravel_index(int(np.argmax(d)), d.shape)
    h, w = d.shape[:2]
    in_border = not (border <= where[0] < h - border and border <= where[1] < w - border)
    return {"max_all": float(d.max()),
            "where": tuple(int(i) for i in where),
            "in_border": in_border,
            "max_interior": float(d[border:h - border, border:w - border].max())}


def measured_site_check(rgb, mosaic, edge=1):
    """How much a demosaicer changed the values it was given (it should change none).

    At every site, the color the sensor measured there is already known, so a
    demosaicer should fill in only the two missing colors and hand the measured
    one back untouched. This compares output[site, measured color] with the
    mosaic value, bit for bit.

    Parameters
    ----------
    rgb : float array (H, W, 3), demosaiced output.
    mosaic : float array (H, W), the RGGB mosaic that was demosaiced.
    edge : int, width of the outer frame reported separately (1 = outermost ring),
        because border handling is where implementations differ.

    Returns
    -------
    dict with
        "sites"      : number of measured sites checked (H * W)
        "changed"    : how many came back different (exact comparison)
        "on_edge"    : how many of those lie within ``edge`` of the frame
        "max_abs"    : largest |output - mosaic| over measured sites
        "exact"      : True if every measured site is bit-identical
    """
    rgb = np.asarray(rgb, float)
    mosaic = np.asarray(mosaic, float)
    masks = rggb_masks(mosaic.shape)
    measured = np.take_along_axis(rgb, np.argmax(masks, axis=-1)[..., None], axis=-1)[..., 0]
    changed = measured != mosaic
    h, w = mosaic.shape
    ring = np.ones((h, w), bool)
    ring[edge:h - edge, edge:w - edge] = False
    return {"sites": int(mosaic.size),
            "changed": int(changed.sum()),
            "on_edge": int((changed & ring).sum()),
            "max_abs": float(np.abs(measured - mosaic).max()),
            "exact": not changed.any()}


def psnr(estimate, reference, peak=1.0, margin=0):
    """Peak signal-to-noise ratio of ``estimate`` against ``reference``, in dB.

        MSE  = mean over pixels and channels of (estimate - reference)^2
        PSNR = 10 log10( peak^2 / MSE )

    ``peak`` is the largest value the signal can take, here 1.0 because the
    reference is linear light normalized so that saturation = 1. Every 6.02 dB
    is a halving of the RMS error. Unlike psu.psnr (Prof. McNames), nothing is
    clipped here: MHC overshoot outside [0, 1] counts as error, as it should
    for a stage whose output feeds later linear processing.

    Parameters
    ----------
    estimate, reference : float arrays, same shape (H, W) or (H, W, 3).
    peak : float, the signal's maximum possible value.
    margin : int, pixels excluded on every side before averaging (0 = whole frame).

    Returns
    -------
    float, dB (inf if the images are identical over the region).
    """
    e = np.asarray(estimate, float)
    r = np.asarray(reference, float)
    if margin:
        e = e[margin:-margin, margin:-margin]
        r = r[margin:-margin, margin:-margin]
    mse = np.mean((e - r) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(peak ** 2 / mse))


def psnr_sampling_error(n_pixels):
    """Standard error (dB) of a PSNR estimated from `n_pixels` independent Gaussian-noise errors.

    Math: for zero-mean Gaussian errors the sample MSE has relative standard deviation sqrt(2 / n),
    and PSNR = -10 log10(MSE) changes by (10 / ln 10) times a relative change in MSE, so
        sd(PSNR) = (10 / ln 10) sqrt(2 / n)  ~ 4.343 sqrt(2 / n)  (0.004 dB for 3 million pixels).
    Assumes independent pixels and one fixed noise realization's sampling only; it does not include
    run-to-run variation such as a different network seed.
    """
    return float(10 / np.log(10) * np.sqrt(2 / n_pixels))


def box_downsample(image, factor=2):
    """Average non-overlapping ``factor`` x ``factor`` blocks into one pixel each.

        out[i, j] = mean of image[f*i : f*i + f, f*j : f*j + f]   (per channel)

    If the noise in each pixel is independent with standard deviation sigma,
    the mean of n = factor^2 pixels has standard deviation sigma / sqrt(n):
    factor 2 averages 4 pixels and halves the noise. The cost is resolution:
    the output is 1/factor the size in each direction. The finest scene detail
    is averaged away, and what remains spans fewer pixels (higher spatial
    frequency in cycles per pixel), which makes demosaicing harder. Rows/columns
    that do not fill a whole block are dropped.

    Parameters
    ----------
    image : float array (H, W) or (H, W, C).
    factor : int, block size.

    Returns
    -------
    float array (H // factor, W // factor[, C]).
    """
    x = np.asarray(image, float)
    h, w = (x.shape[0] // factor) * factor, (x.shape[1] // factor) * factor
    x = x[:h, :w]
    return x.reshape(h // factor, factor, w // factor, factor, *x.shape[2:]).mean(axis=(1, 3))


# ---------------------------------------------------------------------------
# Separating noise from content difficulty (HW5 item 15b)
# ---------------------------------------------------------------------------

def estimate_noise_model(mosaic_rggb, n_bins=24, max_signal=0.9):
    """Fit a signal-dependent noise model  var(s) = a * s + b  from ONE raw frame.

    Each G1 site (red row) has four diagonal neighbors, all G2 sites (blue row),
    one pixel away. Comparing a G1 value with the mean of those four:

        d = G1 - (G2_nw + G2_ne + G2_sw + G2_se) / 4

    cancels the scene wherever it is locally flat OR a linear slope, so d is
    mostly noise even in textured areas. With independent noise of variance
    sigma^2 per pixel,  var(d) = sigma^2 + 4 * sigma^2 / 16 = 1.25 sigma^2.
    (The simpler G1 - G2 pair cancels only flat regions: on a textured test
    image it overestimated the shot-noise slope by about 60%.)

    The noise grows with the signal (photon shot noise, the "a * s" term) on
    top of a constant floor (read noise, "b"): the Poisson-Gaussian model from
    Project 1, in linear units. Pixels are binned by signal s; in each bin
    sigma^2 is estimated robustly from the median absolute deviation,
        sigma^2 = (1.4826 * MAD(d))^2 / 1.25,
    so edges (large |d| at a few pixels) barely move it. A weighted straight-
    line fit through the bins gives a and b. Every pixel of a Bayer sensor has
    the same gain, so the same model applies to R and B in these
    (pre-white-balance) linear units.

    Parameters
    ----------
    mosaic_rggb : float array (H, W), RGGB, linear light, one raw frame.
    n_bins : int, number of signal bins (equal pixel counts per bin).
    max_signal : float, bins above this are dropped (clipping near saturation
        squeezes the noise and would bias the fit).

    Returns
    -------
    dict with "a", "b" (var = a*s + b), and "signal", "variance", "count"
    per bin, for plotting the fit.
    """
    m = np.asarray(mosaic_rggb, float)
    h, w = (m.shape[0] // 2) * 2, (m.shape[1] // 2) * 2
    center = m[2:h - 2:2, 3:w - 1:2]                     # G1 sites, 2 px from the edge
    neighbors = (m[1:h - 3:2, 2:w - 2:2] + m[1:h - 3:2, 4:w:2]
                 + m[3:h - 1:2, 2:w - 2:2] + m[3:h - 1:2, 4:w:2]) / 4
    s, d = ((center + neighbors) / 2).ravel(), (center - neighbors).ravel()
    keep = s < max_signal
    s, d = s[keep], d[keep]
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n_bins - 1)
    sig, var, cnt = [], [], []
    for k in range(n_bins):
        dk = d[idx == k]
        if dk.size < 100:
            continue
        mad = np.median(np.abs(dk - np.median(dk)))
        sig.append(s[idx == k].mean())
        var.append((1.4826 * mad) ** 2 / 1.25)
        cnt.append(dk.size)
    sig, var, cnt = map(np.asarray, (sig, var, cnt))
    a, b = np.polyfit(sig, var, 1, w=np.sqrt(cnt) / np.maximum(var, 1e-30))
    return {"a": float(a), "b": float(b), "signal": sig, "variance": var, "count": cnt}


def restore_single_frame_noise(quiet_reference, model, rng):
    """Add noise to a 2x2 box-averaged reference until it is as noisy as the original.

    In the single-frame reference, R and B are single pixels with variance
    var(s) = a*s + b, and G is the mean of two pixels with var(s)/2. Box-averaging
    4 such reference pixels divides each variance by 4. Adding independent
    Gaussian noise with the missing 3/4 brings it back:

        var_quiet + 3/4 var_ref = 1/4 var_ref + 3/4 var_ref = var_ref

    The result has the quiet reference's (harder) content but the single
    frame's noise level, so it changes one factor at a time.

    Parameters
    ----------
    quiet_reference : float array (H, W, 3), from box_downsample(reference, 2).
    model : dict from estimate_noise_model().
    rng : numpy Generator (fix the seed for reproducibility).

    Returns
    -------
    float array (H, W, 3).
    """
    q = np.asarray(quiet_reference, float)
    var_ref = np.maximum(model["a"] * q + model["b"], 0.0)
    var_ref[..., 1] /= 2                      # G in the reference is a mean of two pixels
    return q + rng.normal(0.0, 1.0, q.shape) * np.sqrt(0.75 * var_ref)


# ---------------------------------------------------------------------------
# Item 18: where the gradient correction does not help
# ---------------------------------------------------------------------------

def find_mhc_worse(reference, bilinear, mhc, size=48, top=4, rank_by="difference",
                   margin=4, max_per_hint=None):
    """Windows where MHC's error is larger than bilinear's, worst first, non-overlapping.

    Per window (stride size/2), with squared error averaged over pixels and R, G, B:

        mse_b, mse_m = mean (bilinear - ref)^2, mean (MHC - ref)^2
        "difference": rank by  mse_m - mse_b         (largest absolute loss; favors
                                                      bright, high-contrast places)
        "ratio":      rank by  10 log10(mse_m / mse_b) dB  (largest relative loss;
                                                      also finds dark, flat, noisy
                                                      places where both errors are small)

    Only windows where MHC is worse are kept. Picks are greedy and do not overlap,
    so the list covers different places rather than one spot shifted by a few pixels.
    Each pick is re-centered on where MHC's excess error concentrates. A long edge
    can supply every one of the worst places; ``max_per_hint`` caps how many picks
    share one heuristic hint, so the list also covers different KINDS of failure.

    Each result also carries descriptors of the reference in that window, to help
    name which MHC assumption broke (see describe_window()).

    Parameters
    ----------
    reference, bilinear, mhc : float arrays (H, W, 3), linear light.
    size : int, window and crop side.
    top : int, how many places to return.
    rank_by : "difference" or "ratio".
    margin : int, frame width excluded (border rules, not the algorithms, differ there).
    max_per_hint : int or None, most picks allowed per hint (None = no limit).

    Returns
    -------
    list of dicts, worst first: "row", "col" (crop top-left, kept inside the frame),
    "mse_bilinear", "mse_mhc", "loss_db" (10 log10 mse_m / mse_b, > 0 = MHC worse),
    plus everything from describe_window().
    """
    if rank_by not in ("difference", "ratio"):
        raise ValueError("rank_by must be 'difference' or 'ratio'")
    ref = np.asarray(reference, float)
    eb = ((np.asarray(bilinear, float) - ref) ** 2).mean(axis=2)
    em = ((np.asarray(mhc, float) - ref) ** 2).mean(axis=2)
    h, w = eb.shape
    step = size // 2
    cands = []
    for r in range(margin, h - margin - size + 1, step):
        for c in range(margin, w - margin - size + 1, step):
            sl = (slice(r, r + size), slice(c, c + size))
            mb, mm = eb[sl].mean(), em[sl].mean()
            if mm <= mb or mb == 0:
                continue
            score = mm - mb if rank_by == "difference" else np.log10(mm / mb)
            cands.append((score, r, c, mb, mm))
    cands.sort(reverse=True)

    picked, taken = [], []
    stats = image_stats(ref)
    per_hint = {}
    for score, r, c, mb, mm in cands:
        # Re-center on the excess error so the crop shows the problem, not a window corner.
        sl = (slice(r, r + size), slice(c, c + size))
        excess = np.clip(em[sl] - eb[sl], 0, None)
        rr, cc = np.mgrid[r:r + size, c:c + size]
        cr = (rr * excess).sum() / excess.sum()
        ccol = (cc * excess).sum() / excess.sum()
        row = int(np.clip(round(cr) - size // 2, 0, h - size))
        col = int(np.clip(round(ccol) - size // 2, 0, w - size))
        # Skip crops that overlap one already picked (compare the crops actually shown).
        if any(abs(row - pr) < size and abs(col - pc) < size for pr, pc in taken):
            continue
        desc = describe_window(ref, row, col, size, stats)
        if max_per_hint is not None and per_hint.get(desc["hint"], 0) >= max_per_hint:
            continue
        per_hint[desc["hint"]] = per_hint.get(desc["hint"], 0) + 1
        taken.append((row, col))
        info = {"row": row, "col": col, "mse_bilinear": float(mb), "mse_mhc": float(mm),
                "loss_db": float(10 * np.log10(mm / mb))}
        info.update(desc)
        picked.append(info)
        if len(picked) == top:
            break
    return picked


def image_stats(reference):
    """Whole-image quantities describe_window() compares each window against.

    Computed once per image so that describing many windows stays cheap.

    Returns
    -------
    dict: "gx", "gy" (green gradients), "gains" (gray-world, G = 1),
    "flat_threshold" (75th percentile of squared gradient: at or below = flat),
    "dark_threshold" (25th percentile of green: below = dark), "shape".
    """
    ref = np.asarray(reference, float)
    gy, gx = np.gradient(ref[..., 1])
    means = ref.reshape(-1, 3).mean(axis=0)
    return {"gx": gx, "gy": gy, "gains": means[1] / means,
            "flat_threshold": float(np.percentile(gx ** 2 + gy ** 2, 75)),
            "dark_threshold": float(np.percentile(ref[..., 1], 25)),
            "shape": ref.shape[:2]}


def describe_window(reference, row, col, size, stats=None):
    """Simple descriptors of a reference window, and a HEURISTIC guess at what it is.

    Descriptors (reference in linear light, camera RGB):
        level     : mean green, 0 = black, 1 = saturation
        peak      : largest value of any channel (near 1 = clipping)
        chroma    : 90th percentile over pixels of (max - min) / max of the
                    gray-world-balanced RGB; 0 = neutral gray, 1 = fully saturated color
        strength  : mean squared green gradient (how much edge or texture)
        coherence : structure-tensor coherence (1 = parallel edges, 0 = texture/noise)
        radius    : distance of the window center from the frame center,
                    as a fraction of the half-diagonal (1 = a corner)

    The "hint" applies fixed thresholds to these, in this order: near clipping,
    dark and flat, colored edge, edge near a corner, fine texture, edge or line.
    It is a starting point for looking, not a diagnosis.

    Parameters
    ----------
    reference : float array (H, W, 3), linear light.
    row, col, size : the window.
    stats : dict from image_stats(reference); computed here if not given.

    Returns
    -------
    dict with the descriptors above and "hint".
    """
    ref = np.asarray(reference, float)
    if stats is None:
        stats = image_stats(ref)
    gx, gy = stats["gx"], stats["gy"]
    sl = (slice(row, row + size), slice(col, col + size))
    win = ref[sl]
    balanced = np.maximum(win * stats["gains"], 1e-6)   # floor: black gives chroma 0, not 0/0
    chroma = np.percentile((balanced.max(axis=2) - balanced.min(axis=2))
                           / balanced.max(axis=2), 90)
    sxx, syy, sxy = (gx[sl] ** 2).sum(), (gy[sl] ** 2).sum(), (gx[sl] * gy[sl]).sum()
    strength = (sxx + syy) / win[..., 0].size
    coherence = np.hypot(sxx - syy, 2 * sxy) / max(sxx + syy, 1e-30)
    h, w = stats["shape"]
    radius = np.hypot(row + size / 2 - h / 2, col + size / 2 - w / 2) / np.hypot(h / 2, w / 2)
    level, peak = float(win[..., 1].mean()), float(win.max())
    # Thresholds relative to the whole image where possible.
    flat = strength <= stats["flat_threshold"]
    if peak >= 0.98:
        hint = "near clipping"
    elif level < stats["dark_threshold"] and flat:
        hint = "dark and flat (noise)"
    elif chroma > 0.4 and not flat:
        hint = "colored edge"
    elif radius > 0.75 and not flat:
        hint = "edge near a corner (lateral CA?)"
    elif coherence < 0.5 and not flat:
        hint = "fine texture"
    else:
        hint = "edge or line"
    return {"level": level, "peak": peak, "chroma": float(chroma),
            "strength": float(strength), "coherence": float(coherence),
            "radius": float(radius), "hint": hint}
