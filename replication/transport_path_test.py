"""Independence tests for one synchronously observed pair of paths.

Prefer independently resolved increments or filtered readings via input_kind.
For levels see the input contract below and certified_levy_test. The grid
must be equally spaced and yield at least two pairs.
NumPy and the Python standard library suffice.

Examples
--------
>>> import numpy as np
>>> rng = np.random.default_rng(43)
>>> n = 4096
>>> t = np.arange(n + 1) / n
>>> g, z = np.c_[np.zeros(2), rng.normal(size=(2, n))].cumsum(1) / np.sqrt(n)
>>> y = 0.8 * g + 0.6 * z
>>> result = transport_test(g**2 - t, y**3 - 3*t*y, "gaussian", seed=1, levels_resolved=True)
>>> result.pairs
27
>>> count = np.r_[0, rng.poisson(5/n, n).cumsum()]
>>> result = transport_test(count, count, "levy", B=199, seed=2)
>>> result.pairs
4096
>>> drift = np.full(1000, 1/1000)
>>> transport_test(drift, drift, "levy", input_kind="increments", B=99, seed=10).equal
100

Choose the model, observation scheme and significance level before seeing
the data. Reject when result.pvalue <= alpha. Choose B with 1/(B+1) <= alpha
for consistency. All guarantees assume exact observations without noise.
The ordinary implementation uses float64. Floating levels require an
explicit resolution assumption. For once-rounded Lévy levels the separate
certified_levy_test gives a conservative rank by integer arithmetic.
"""

import math
import operator
from fractions import Fraction
from typing import NamedTuple

import numpy as np

__all__ = ["TransportResult", "UnresolvedVariationError", "transport_test",
           "CertifiedRank", "certified_levy_test"]


_BASE = (1.0, math.sqrt(2.0), math.sqrt(3.0))
_H = math.sqrt(2)
_U = (1., _H, -1. - _H)
_FOURIER_PAIRS = {
    "levy_long_unpaired": tuple(pair for a, b in ((1., 2.), (_H, 1.+_H))
                                for pair in ((a, a), (a, -b), (b, -a), (b, b))),
    "levy_long_unpaired_grid": tuple((a, b) for a in _U for b in _U),
    "levy_long": tuple((a, b) for a in _BASE for b in (a, -a)),
    "levy_long_eight": tuple((a, b) for a in _BASE[:2]
                             for c in _BASE[:2] for b in (c, -c)),
    "levy_long_residue": tuple((a, b) for a in _BASE[:2]
                               for b in (1., -1., _BASE[1], 2 - _BASE[1])),
}


class TransportResult(NamedTuple):
    """Rank test output. The count of equal scores includes the observed one."""

    statistic: float
    pvalue: float
    pairs: int
    greater: int
    equal: int


class UnresolvedVariationError(ValueError):
    """The ordinary level interface lacks a resolution guarantee."""


class CertifiedRank(NamedTuple):
    """Conservative upper p-value for true inputs compatible with stored levels."""

    pvalue: Fraction
    pairs: int
    possible_competitors: int  # Among B random permutations, excludes identity.


def _enclose_centered(levels):
    """Enclose n times each true centred increment, up to a common scale.

    In units of half the smallest subnormal for the input format, all
    levels and radii are integers. Half an ulp on the larger side includes
    both inverse-rounding endpoints even at a power of two and at zero.
    """
    if np.ma.is_masked(levels):
        raise ValueError("masked levels are not supported")
    x = np.asarray(levels)
    if x.dtype.kind != "f" or x.itemsize not in (2, 4, 8):
        raise TypeError("pass a float16/32/64 array in its original recording precision")
    if x.ndim != 1 or x.size < 3 or not np.isfinite(x).all():
        raise ValueError("expected at least three finite levels per path")
    n = x.size - 1
    info = np.finfo(x.dtype)
    min_exp = int(info.minexp)
    bits = int(info.nmant) + 1 - min_exp
    stored, errors = [], []
    for v in x.tolist():
        p, q = float(v).as_integer_ratio()
        # q is a power of two. The smallest positive stored unit is 2.
        j = p << (bits + 1 - q.bit_length())
        stored.append(j)
        errors.append(1 << max(0, abs(j).bit_length() - 1 - bits - min_exp))
    total = stored[-1] - stored[0]
    radius = errors[0] + errors[-1]
    lo, hi = [], []
    for i in range(n):
        center = n*(stored[i+1] - stored[i]) - total
        error = n*(errors[i+1] + errors[i]) + radius
        lo.append(center - error)
        hi.append(center + error)
    # Keep centres and radii exact until this final outward rounding.
    # With endpoints in [-K,K], n*K**4 fits in signed int64.
    K = math.isqrt(math.isqrt((2**63 - 1)//n))
    M = max(max(hi), -min(lo))
    return (np.array([(a*K)//M for a in lo], dtype=np.int64),
            np.array([-((-a*K)//M) for a in hi], dtype=np.int64))


def _numerator_bounds(u, v):
    """Integer bounds for dot product squared plus sum of squared products."""
    a, b = u
    c, d = v
    ac, ad, bc, bd = a*c, a*d, b*c, b*d
    low = np.minimum(np.minimum(ac, ad), np.minimum(bc, bd))
    high = np.maximum(np.maximum(ac, ad), np.maximum(bc, bd))
    left, right = int(low.sum()), int(high.sum())
    near = np.maximum(0, np.maximum(low, -high))
    far = np.maximum(-low, high)
    # Python integers avoid overflow in the final squares and addition.
    return (max(0, left, -right)**2 + int(near @ near),
            max(-left, right)**2 + int(far @ far))


def certified_levy_test(x, y, *, B=999, seed=None):
    """Conservative rank for correctly rounded Lévy levels on a uniform grid.

    Each argument must retain the actual float16/32/64 recording precision.
    Each level must have been rounded ONCE to nearest from the exact level.
    Upstream arithmetic, measurement noise, decimal quantization and casts
    from less precise storage invalidate that assumption. Supply the complete
    paths, including initial values. Use only for the fixed-interval 'levy'
    statistic with weight one. A Fraction p-value avoids rounding the cutoff.

    The true denominator is permutation invariant. For every input in the
    rounding intervals, the identity numerator is at least L and permutation
    j's numerator is at most U_j. If the true denominator vanishes, L=0.
    Counting every U_j >= L against rejection therefore yields an upper bound
    on the exact randomized p-value for the same permutations. This rule
    can be very conservative, including p=1 for uninformative enclosures.
    """
    if isinstance(B, (bool, np.bool_)):
        raise TypeError("B must be a positive integer")
    B = operator.index(B)
    if B < 1:
        raise ValueError("B must be a positive integer")
    u, v = _enclose_centered(x), _enclose_centered(y)
    m = len(u[0])
    if len(v[0]) != m:
        raise ValueError("x and y must use the same grid")
    rng = np.random.default_rng(seed)
    lower, _ = _numerator_bounds(u, v)
    count = 0
    for _ in range(B):
        order = rng.permutation(m)
        if lower == 0:
            count += 1
        else:
            _, upper = _numerator_bounds(u, (v[0][order], v[1][order]))
            count += int(upper >= lower)
    return CertifiedRank(Fraction(count + 1, B + 1), m, count)


def _column(values, name):
    if np.ma.is_masked(values) or np.iscomplexobj(values):
        raise ValueError(f"{name} must contain unmasked real values")
    raw = np.asarray(values)
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite 1D array of at least two values")
    # Bounded exact integers and their first and second differences fit
    # exactly in binary64. The power-of-two rescaling preserves this.
    if raw.dtype.kind in "iu" and np.max(np.abs(a)) <= 2**50:
        return a, None
    # Keep the storage precision even after conversion to float64.
    dtype = raw.dtype if raw.dtype.kind == "f" and raw.itemsize < 8 else np.dtype(np.float64)
    return a, dtype


def _from_levels(levels, dtype, name, *, rescale, starts=None):
    """Apply the selected linear filter and screen its retained readings."""
    exponent = math.frexp(float(np.max(np.abs(levels))))[1] if rescale else 0
    with np.errstate(under="ignore"):
        scaled = np.ldexp(levels, -exponent) if rescale else levels
        readings = np.diff(scaled)
        if starts is not None:
            readings = np.diff(readings)[starts]
        if dtype is None or np.all(readings == readings[0]):
            return readings

        # One spacing per level covers rounding in its original format.
        # Carry that uncertainty through the same scaling and the absolute
        # stencil, with headroom for the arithmetic of the differences.
        tiny = float(np.nextafter(dtype.type(0), dtype.type(1)))
        error = float(np.finfo(dtype).eps) * np.abs(levels) + tiny
        if rescale:
            error = np.ldexp(error, -exponent) + np.nextafter(0., 1.)
        radius = error[1:] + error[:-1]
        if starts is not None:
            radius = (radius[1:] + radius[:-1])[starts]
        radius *= 4.

    # At the ends of the float64 range an outward endpoint can be infinite.
    with np.errstate(over="ignore"):
        unresolved = np.max(readings - radius) <= np.min(readings + radius)
    if unresolved:
        kind = "increments" if starts is None else "filtered"
        raise UnresolvedVariationError(
            f"{name}: {kind} variation is unresolved at the precision of the "
            "levels. All rounding intervals admit a common constant. No "
            f"p-value computed. Supply independently resolved readings via "
            f"input_kind='{kind}' or recompute from higher-precision data.")
    return readings


def _gaussian_indices(n, *, adjacent=False):
    # Correct any rounding at perfect powers in floor(n**(2/5)).
    m = int(n ** 0.4)
    while (m + 1) ** 5 <= n * n:
        m += 1
    while m ** 5 > n * n:
        m -= 1
    stride = 1 if adjacent else 1 + math.isqrt(math.isqrt(m - 1))  # ceil(m**(1/4))
    start = n // 2
    if m < 2 or start + (m - 1) * stride + 2 > n:
        raise ValueError("the grid is too short for the Gaussian sampling rule")
    return start + stride * np.arange(m)


def _gaussian_wide_indices(n):
    m, stride = math.floor(n / math.log(n) ** 2), math.ceil(math.log(n))
    start = n // 2
    if m < 2 or start + (m - 1) * stride + 2 > n:
        raise ValueError("the grid is too short for the logarithmic mesh")
    return start + stride * np.arange(m)


def _rescale(a):
    # A common power of two leaves the polynomial statistic unchanged.
    exponent = math.frexp(float(np.max(np.abs(a))))[1]
    return np.ldexp(a, -exponent)


def _center(a):
    # Subtract a fixed offset before averaging. The midpoint and accurate
    # sum do not depend on the order, and constant vectors become exact zeros.
    z = a - (0.5 * a.min() + 0.5 * a.max())
    return z - math.fsum(z) / z.size


def _adjacent_variance(H, lags=512):
    """Bartlett factor at stride one. Scalar or vector H, default 512 positive lags.

    Subtract the quadratic (zero fourth difference) before differencing to
    avoid cancellation at H close to 1.  The denominator uses expm1 too.
    """
    d = 2. * (np.asarray(H, dtype=np.float64) - 1.)
    if np.any((d < -1.) | (d >= 0.) | ~np.isfinite(d)):
        raise ValueError("H must lie in [1/2,1)")
    k = np.abs(np.arange(-1., lags + 3.))
    u = k**2 * np.expm1(d[..., None] * np.log(np.maximum(1., k)))
    corr = np.diff(u, n=4, axis=-1) / (8.*np.expm1(d[..., None]*math.log(2.)))
    return 1. + 2.*np.sum(corr**2, axis=-1)


def _adjacent_factor(x):
    if len(x) < 4:
        raise ValueError("gaussian_adjacent requires at least four pairs")
    u = _rescale(_center(_rescale(x)))
    d = _center(u[:-2] + 2*u[1:-1] + u[2:])
    qu, qd = math.fsum(u*u), math.fsum(d*d)
    H = .5 if qu*qd == 0 else min(1.-1./len(x), max(.5, .5*math.log2(qd/qu)))
    return float(_adjacent_variance(H, max(512,math.ceil(math.sqrt(len(x))))))


def _polynomial_score(x, y, weight=1.0):
    u = _rescale(_center(_rescale(x)))
    v = _rescale(_center(_rescale(y)))
    denominator = math.fsum(u * u) * math.fsum(v * v)
    if denominator == 0.0:
        return None  # Every arrangement scores zero.

    def score(order, variance=1.):
        products = u * v[order]
        return (math.fsum(products) ** 2 / variance + weight * math.fsum(products * products)) / denominator

    return score


def _characters(a, frequencies):
    modes = np.exp(1j * (np.asarray(frequencies)[:, None] * a))
    for row in modes:
        row.real[:] = _center(row.real)
        row.imag[:] = _center(row.imag)
    return modes


def _fourier_score(x, y, frequencies):
    # Each signed frequency is included explicitly, so do not conjugate.
    a, b = zip(*frequencies)
    u = _characters(x, a)
    v = _characters(y, b)
    n = x.size

    # For repeated increments, a small contingency table avoids evaluating
    # identical products on every permutation. Ties with identical cell
    # counts are preserved exactly in the floating-point computation.
    _, i, ix = np.unique(x, return_index=True, return_inverse=True)
    _, j, iy = np.unique(y, return_index=True, return_inverse=True)
    cells = i.size * j.size
    if cells <= n:
        weights = (u[:, i, None] * v[:, None, j]).reshape(len(a), cells)
        offsets = ix * j.size

        def score_counts(order):
            counts = np.bincount(offsets + iy[order], minlength=cells)
            z = weights @ counts
            return np.vdot(z, z).real / (n * n)

        return score_counts

    def score(order):
        products = u * v[:, order]
        return math.fsum(
            math.fsum(z.real) ** 2 + math.fsum(z.imag) ** 2 for z in products
        ) / (n * n)

    return score


def _moment_score(x, y):
    # Centre each set of increments before squaring. The means and variances
    # of the two columns are invariant under permutations. Rank d22 itself
    # in the upper tail, retaining its sign even when d22 is negative.
    a = _center(_center(x) ** 2)
    b = _center(_center(y) ** 2)

    def score(order):
        return math.fsum(a * b[order]) / x.size

    return score


def transport_test(x, y, model, *, B=999, seed=None, randomized=True, scale=None,
                   frequency=None, weight=1.0, input_kind="levels",
                   levels_resolved=False):
    """Test independence of two processes from a single pair of paths.

    Inputs and numerical resolution
    -------------------------------
    The ordinary level route takes complete, equally spaced paths with
    initial values. It accepts exact integer arrays of magnitude <= 2**50
    by default. Other levels require levels_resolved=True. This explicitly
    asserts that the retained readings can be reliably computed in float64
    from the supplied levels. Never assert this merely because the observed
    variation is nonzero. For once-rounded Lévy levels consider the separate
    certified_levy_test instead. The retained constant-column diagnostic
    is an additional warning only. On each nonconstant transformed
    column, form intervals about the retained readings with radius four
    times the sum of eps*abs(level) + tiny over their stencil, with weights
    (1, 1) or (1, 2, 1). Here eps is the gap above one and tiny is the
    smallest positive subnormal of the supplied floating dtype or float64,
    whichever is coarser. In polynomial modes the levels and uncertainties
    share a power-of-two rescaling with an additional float64 subnormal
    allowance per rescaled level. A common intersection means a constant
    reading cannot be excluded by this screen, so UnresolvedVariationError
    is raised. Exactly constant readings retain their ordinary tie rule.

    Use input_kind="increments" for levy, levy_moment and all levy_long
    modes to pass paired increments directly, in their original units.
    For integrated_levy use input_kind="filtered" with second
    differences at starts 0, 2, ... . For the three Gaussian modes the
    same keyword expects the second differences already selected by the
    corresponding sampling rule. Supply at least two pairs and no initial
    level. Direct inputs are treated as resolved readings. Construct them
    independently or in sufficient precision before conversion to float64.
    Differencing the same rounded levels externally bypasses the diagnostic
    and reproduces the original hazard. The screen cannot detect every
    rounding error, lost variation, upstream measurement or quantization
    error. Its acceptance does not certify the exact-observation assumptions.

    Models
    ------
    gaussian
        On [0, 1], each coordinate is a separate smooth function of time and
        one of two jointly Gaussian standard fractional Brownian drivers of
        common H in [1/2, 1) and constant correlation r. The functions must be
        C² near time 1/2 and their input derivatives nonzero there almost
        surely. Use floor(n**0.4) spaced second forward differences near 1/2.
        Calibration is asymptotic. The test is consistent for fixed r != 0.
    gaussian_wide
        Same model, using floor(n / log(n)**2) pairs at stride ceil(log(n)).
        Here and throughout, log is the natural logarithm.
    gaussian_adjacent
        Same model. Retain floor(n**0.4) adjacent differences near 1/2,
        at least four pairs. Estimate H from the first column. Adjust only
        the observed linear term, using max(512, ceil(sqrt(m))) lags. The
        reported rank p-value is asymptotically calibrated. Use weight=1.
    levy
        Bivariate Lévy process on a fixed interval. Use all first differences.
        The test detects a nonzero Brownian cross-covariance or any observed
        simultaneous jump asymptotically. For finite common-jump rate lambda
        and zero Brownian cross-covariance, randomized limiting power over
        length T is 1 - (1-alpha)*exp(-lambda*T). Increasing the sampling rate
        cannot guarantee observing a rare jump.
    integrated_levy
        Each level is a time integral of a coordinate of a bivariate Lévy
        process, up to a constant. Use second differences at stride two on an even
        number of intervals. Same fixed-interval guarantees as "levy".
    levy_long
        Bivariate Lévy process observed with fixed positive spacing over a
        growing time interval. Sum squared characteristic discrepancies at
        (a, ±a) for a in {1, sqrt(2), sqrt(3)}. No moment assumptions.
    levy_long_shrinking
        Same growing-interval model. Retain both signs (a, ±a), where
        a = m**(-1/8) and m is the number of increments. This choice gives
        pointwise consistency without moments or advance marginal knowledge.
    levy_long_eight
        Same growing-interval model. Use the minimal Cartesian grid with eight
        pairs from {1, sqrt(2)} times {±1, ±sqrt(2)}.
    levy_long_residue
        Same model. Use the other optimal grid with opposite residues
        {1, sqrt(2)} times {1, -1, sqrt(2), 2 - sqrt(2)}.
    levy_long_unpaired
        Eight fixed pairs with one relative sign per occupied cell. Use
        the non-Cartesian design D8.
    levy_long_unpaired_grid
        Nine fixed pairs in the Cartesian product D9.
    levy_long_single
        Use one prespecified pair frequency=(u, v). For compound Poisson
        margins with both signs present at each of finitely many magnitudes,
        one location identifies all dependent couplings precisely
        when the sum of the two minimum phase distances exceeds pi. The
        caller must check that condition using the known marginal supports.
    levy_long_known
        Same growing-interval model. Supply scale=a > 0 chosen in advance
        from the two exact marginal laws. Use (a, ±a) with the same empirical
        centring as levy_long. For consistency choose a so that no nonzero
        marginal jump atom z satisfies a*z in 2*pi*Z. The caller supplies
        this information. The function does not estimate it from the data.
    levy_long_random
        Same growing-interval model. Draw a uniform scale A in [1, 2]
        independently of the data, once before the permutations. Use the
        same two locations (A, ±A) throughout. Consistency is pointwise
        for an atomless random scale in the ideal real-valued experiment.
    levy_moment
        Same growing-interval model, assuming finite fourth moments for
        consistency. Use the upper tail of the sample covariance between
        squared centred increments, with divisor equal to the pair count.
        Its sign matters. Choose units so that fourth powers fit in float64.

    Calibration
    -----------
    Keep fixed designs and random scale distributions unchanged as the
    record grows, except for the stated moving designs. For a single point under
    4 + epsilon moments, pass one_point.frequencies(m) as frequency.
    The keyword weight sets the positive w in T_m(w) for gaussian,
    gaussian_wide, levy and integrated_levy. Choose it in advance.
    For other models leave it at the default 1.0.
    The Lévy models admit exact randomized permutation calibration under
    independence. Use an integer B >= 1 and an optional seed accepted by
    numpy.random.default_rng. One permutation of the second coordinate is
    shared across all contrasts in each draw. Computed float64 scores are
    compared without a tolerance. Choose one test before looking at the data.
    With randomized=True, a fresh uniform splits ties, including the observed
    score itself. Even a completely tied record then gives a uniform p-value.
    With randomized=False, ties count against rejection and the test is
    conservative. The returned pairs field counts the transformed pairs used.
    """
    models = ("gaussian", "gaussian_wide", "gaussian_adjacent", "levy_long_shrinking", "levy", "integrated_levy", "levy_moment",
              "levy_long_random", "levy_long_known", "levy_long_single", *_FOURIER_PAIRS)
    if model not in models:
        raise ValueError("model must be one of " + ", ".join(models))
    if isinstance(weight, (bool, np.bool_)) or not isinstance(
            weight, (float, int, np.floating, np.integer)):
        raise TypeError("weight must be a positive real number")
    try:
        weight = float(weight)
    except OverflowError as exc:
        raise ValueError("weight exceeds the float64 range") from exc
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("weight must be finite and positive")
    if weight != 1 and model not in ("gaussian", "gaussian_wide", "levy", "integrated_levy"):
        raise ValueError("weight is only available for T_m(c)")
    if model == "levy_long_known":
        if isinstance(scale, (bool, np.bool_)) or not isinstance(
                scale, (float, int, np.floating, np.integer)):
            raise TypeError("supply the known-marginal scale as a positive real number")
        try:
            scale = float(scale)
        except OverflowError as exc:
            raise ValueError("scale exceeds the float64 range") from exc
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
    elif scale is not None:
        raise ValueError("scale is only used with levy_long_known")
    if model == "levy_long_single":
        if not isinstance(frequency, (tuple, list)) or len(frequency) != 2:
            raise ValueError("supply frequency=(u, v) for levy_long_single")
        if any(isinstance(w, (bool, np.bool_)) or not isinstance(
                w, (float, int, np.floating, np.integer)) for w in frequency):
            raise TypeError("frequency coordinates must be real numbers")
        try:
            frequency = tuple(map(float, frequency))
        except OverflowError as exc:
            raise ValueError("frequency exceeds the float64 range") from exc
        if any(not math.isfinite(w) or w == 0 for w in frequency):
            raise ValueError("frequency coordinates must be finite and nonzero")
    elif frequency is not None:
        raise ValueError("frequency is only used with levy_long_single")
    if isinstance(B, (bool, np.bool_)):
        raise TypeError("B must be a positive integer")
    B = operator.index(B)
    if B < 1:
        raise ValueError("B must be a positive integer")
    if not isinstance(randomized, (bool, np.bool_)):
        raise TypeError("randomized must be boolean")
    second = model in ("integrated_levy", "gaussian", "gaussian_wide", "gaussian_adjacent")
    direct = "filtered" if second else "increments"
    if not isinstance(input_kind, str) or input_kind not in ("levels", direct):
        raise ValueError(f"{model} requires input_kind='levels' or '{direct}'")
    if not isinstance(levels_resolved, (bool, np.bool_)):
        raise TypeError("levels_resolved must be boolean")
    if levels_resolved and input_kind != "levels":
        raise ValueError("levels_resolved applies only to level inputs")
    x, x_dtype = _column(x, "x")
    y, y_dtype = _column(y, "y")
    if x.size != y.size:
        raise ValueError("x and y must use the same grid")

    polynomial = second or model == "levy"
    if input_kind == "levels":
        n = x.size - 1
        if model == "integrated_levy" and n % 2:
            raise ValueError("integrated_levy requires an even number of intervals")
        if n < (4 if model == "integrated_levy" else 2):
            raise ValueError("at least two transformed pairs are required")
        if not levels_resolved:
            for name, dtype in (("x", x_dtype), ("y", y_dtype)):
                if dtype is not None:
                    raise UnresolvedVariationError(
                        f"{name}: {direct} resolution is unknown. Supply independently "
                        f"resolved readings with input_kind='{direct}', or use "
                        "levels_resolved=True only with an independent justification. "
                        "For correctly rounded levels in levy mode see certified_levy_test.")
        starts = None
        if model in ("gaussian", "gaussian_adjacent"):
            starts = _gaussian_indices(n, adjacent=model == "gaussian_adjacent")
        elif model == "gaussian_wide":
            starts = _gaussian_wide_indices(n)
        elif model == "integrated_levy":
            starts = slice(None, None, 2)
        try:
            with np.errstate(over="raise", invalid="raise"):
                dx = _from_levels(x, x_dtype, "x", rescale=polynomial, starts=starts)
                dy = _from_levels(y, y_dtype, "y", rescale=polynomial, starts=starts)
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("increment calculation exceeds the float64 range") from error
    else:
        dx, dy = x, y
    pairs = dx.size

    rng = np.random.default_rng(seed)
    if polynomial:
        if model == "gaussian_adjacent":
            variance = _adjacent_factor(dx)
        score = _polynomial_score(dx, dy, weight)
    else:
        # Rescaling would change the Fourier frequencies or the raw d22.
        try:
            with np.errstate(over="raise", invalid="raise"):
                if model == "levy_moment":
                    score = _moment_score(dx, dy)
                elif model == "levy_long_single":
                    score = _fourier_score(dx, dy, (frequency,))
                elif model in ("levy_long_known", "levy_long_random", "levy_long_shrinking"):
                    if model == "levy_long_shrinking":
                        a = pairs ** (-1 / 8)
                    else:
                        a = scale if model == "levy_long_known" else rng.uniform(1., 2.)
                    score = _fourier_score(dx, dy, ((a, a), (a, -a)))
                else:
                    score = _fourier_score(dx, dy, _FOURIER_PAIRS[model])
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("increment calculation exceeds the float64 range") from error

    if score is None:
        observed, greater, equal = 0.0, 0, B + 1
    else:
        try:
            with np.errstate(over="raise", invalid="raise"):
                if model == 'gaussian_adjacent':
                    observed = float(score(np.arange(pairs), variance))
                else:
                    observed = float(score(np.arange(pairs)))
                greater, equal = 0, 1
                for _ in range(B):
                    value = float(score(rng.permutation(pairs)))
                    greater += int(value > observed)
                    equal += int(value == observed)
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("permutation score exceeds the float64 range") from error

    tie_breaker = float(rng.random()) if randomized else 1.0
    pvalue = (greater + tie_breaker * equal) / (B + 1)
    return TransportResult(float(observed), pvalue, pairs, greater, equal)
