# Choose a test before looking at the record

[Replication instructions](README.md) · [Experimental designs](EXPERIMENTS.md)

For the signed counters, two studies can use exactly the same number of observations. Ask which aspect changes as the sample grows. For denser readings of one fixed interval choose `levy`. For more intervals of the same duration choose `levy_long`. For transformed Gaussian paths the sampling window and the joint covariance model matter. Refer to [the function contract](transport_path_test.py) for the full assumptions.

The examples below are consecutive cells of one Python session in the replication directory. They illustrate the interfaces with small synthetic data.

Prefer independently resolved increments or filtered readings. If using levels, supply synchronous, equally spaced readings including both endpoints and read the input contract below first. All modes require at least two transformed pairs, and the corrected adjacent rule requires at least four. Integrated paths need at least four grid intervals and an even interval count. The theory assumes exact observations. The implementation uses binary64 floating point. Rounding, missed observations and measurement error can affect both the increments and the permutation ranks.

```python
import numpy as np
from transport_path_test import transport_test

# Two signed counters with independent marks and a common rate-one clock.
rng = np.random.default_rng(101)
pp, pm, mp, mm = rng.poisson(0.25, size=(4, 128))
dx, dy = pp + pm - mp - mm, pp - pm + mp - mm
result = transport_test(dx, dy, "levy_long", input_kind="increments", B=999, seed=102)
print(result.statistic, result.pvalue, result.pairs)
```

| Value of `model` | Observation scheme and statistic |
| --- | --- |
| `gaussian` | Separate smooth transformations of fractional Brownian drivers, local second differences and pointwise asymptotic calibration |
| `gaussian_wide` | Same Gaussian model with the logarithmic window at stride ceil(log n). Natural logarithms are used. |
| `gaussian_adjacent` | Adjacent second differences using the power-mesh sample count. Estimate H from the first column and divide only the observed squared linear term by the estimated variance factor. Use weight 1. |
| `levy` | A fixed interval with a refining grid, statistic T built from centred increments |
| `integrated_levy` | Time integrals of Lévy paths on an even number of grid intervals |
| `levy_long` | Fixed step, growing duration, six joint frequency pairs. No moment assumption. |
| `levy_long_shrinking` | Fixed step, m increments, both signs at the scale m^(−1/8). No marginal input. |
| `levy_long_eight` | Fixed step, minimal Cartesian grid {1, √2} × {±1, ±√2} |
| `levy_long_residue` | Fixed step, the other optimal grid type {1, √2} × {1, −1, √2, 2−√2} with opposite residues |
| `levy_long_unpaired` | The eight pairs D₈ with exactly one relative sign at every occupied absolute pair. |
| `levy_long_unpaired_grid` | The nine pairs D₉ in {1, √2, −1−√2} squared. |
| `levy_long_single` | A single preselected pair. Supply `frequency=(u, v)` with finite nonzero coordinates. For fixed points check the marginal supports. For a moving single location use `one_point.frequencies(m)` when both absolute moments of order 4 + ε exist for some ε > 0. |
| `levy_long_known` | Fixed step, two pairs (a, ±a). Supply `scale=a` from the marginal laws before seeing the observations. |
| `levy_long_random` | Fixed step, one independent scale uniform on [1, 2], using both signs at that scale. The idealised pointwise guarantee assumes an atomless scale. |
| `levy_moment` | Fixed step, growing duration, upper tail of the signed covariance of the two squared centred increment columns. Both centring operations use divisor m. Consistency assumes finite fourth moments. |

## Counting the characteristic function values

In Theorem 4.4 we count the distinct arguments required by a fixed list of comparisons, up to complex conjugacy. We count the two marginal functions separately. A marginal evaluation used in several comparisons contributes only once.

| Mode | Joint | First marginal | Second marginal | Total |
| --- | ---: | ---: | ---: | ---: |
| `levy_long` | 6 | 3 | 3 | 12 |
| `levy_long_eight` | 8 | 2 | 2 | 12 |
| `levy_long_residue` | 8 | 2 | 3 | 13 |

Twelve is the minimum for one fixed list that determines independence for all bivariate Lévy laws when we must obtain the marginal values too. The count describes the population comparisons. It does not measure running time or the number of observations. If the marginals are known before selection, or the locations vary with sample size, the question changes.

## Numerical resolution and direct inputs

Prefer independently resolved increments in the original units, with no initial zero. For integrated paths pass the second differences at starts 0, 2, …, with a shared endpoint between successive triples. For Gaussian tests pass the selected second differences in time order. These modes rely on the observations having been resolved independently or from sufficiently precise inputs. Differencing the same rounded levels outside the function can reproduce the original false rejections.

The following example uses the same integer-valued increments above to illustrate the fixed-interval interface. Interpreting 128 increments as covering one unit of time changes the corresponding Poisson rate to 128.

```python
fixed = transport_test(dx, dy, "levy", input_kind="increments", B=99, seed=10)
print(fixed.pvalue)
```

For Gaussian data let `u` and `v` be the adjacent second differences selected near the midpoint of the observation interval. Use `transport_test(u, v, "gaussian_adjacent", input_kind="filtered", B=99)`.

Use `input_kind="increments"` for long-record and moment tests too. For adjacent differences the variance series uses max(512, ceil(√m)) positive lags. Only the observed linear square is corrected.

With `input_kind="levels"` the ordinary routine accepts exact integer arrays with absolute values at most 2^50. Other levels require an explicit assertion, `levels_resolved=True`, that the selected readings can be reliably computed in binary64 from the supplied levels. Without this assertion floating levels raise `UnresolvedVariationError` before any permutations. The remaining constant-column diagnostic can flag a nonconstant set of differences whose intervals all contain one value. Passing that check does **not** imply numerical resolution. Never enable the flag merely to suppress an error. Supply direct readings instead when possible. The ordinary randomized tie rule applies to constant readings.

For resolved **uncentred** adjacent second differences `u, v`, use `efficiency.prewhiten(u, v, n)` to obtain the trace-adjusted absolute statistic. Compare it with the two-sided standard normal cutoff. The optional argument `trace=False` omits the trace adjustment and can be very conservative on moderate grids. This separate diagnostic accepts a vector pair or one pair per array row. It has quadratic storage and cubic running time per record for m retained differences. It assumes adequate precision in the input differences. It does not check rounding enclosures.

For fixed-interval Lévy paths whose true levels were rounded **once to nearest**, there is a conservative alternative for the statistic with unit weight.

```python
from fractions import Fraction
from transport_path_test import certified_levy_test
# These small integer levels are exactly representable as binary64 values.
x = np.r_[0, dx.cumsum()].astype(np.float64)
y = np.r_[0, dy.cumsum()].astype(np.float64)
bound = certified_levy_test(x, y, B=99, seed=10)
reject = bound.pvalue <= Fraction(1, 20)
```

Retain each array’s original float16, float32 or float64 dtype. The rounding assumption excludes upstream accumulation error, measurement error, decimal truncation and promotion from a lower-precision recording. The function returns an exact rational upper p-value, the number of pairs and the count of possible competitors among B permutations. Its finite-sample guarantee follows from the permutation-independent denominator and outward integer enclosures of the numerators. It may have low power and can return one even with genuine variation.

Run `python3 -B reproduce.py --only near_drift` to regenerate `near_drift_results.txt`. The constant-column comparison intentionally asserts resolution in order to reproduce the earlier unprotected calculation. The script verifies that each null pair is refused by the ordinary level interface, compares direct increments and the certified rule, and reuses the first clock in both coordinates as a positive control. The 1,000 records use PCG64 seed 36233 for each jump scale, ranks use seeds 0 through 999, and the grid has 2,002 cells. The deterministic comparisons in `precision_diagnostics.py` likewise exercise the earlier screen by explicit opt-in. See `test_certified.py` for the independent near-drift regression, extreme-value arithmetic checks and a rational comparison on exact preimages.

## Randomisation and calibration

Use independent randomisation for future records. For growing-record consistency, keep a fixed list or a fixed independent scale distribution, or use the sequence in `levy_long_shrinking`. Hold every realised scale fixed across all permutations of its record. For an upper-tail test reject if `result.pvalue <= alpha`. Use a fixed permutation count B with 1/(B+1) no larger than alpha for the consistency statements. The default splits ties at random, even for a fully tied record. Passing `randomized=False` gives a conservative rule. The field `pairs` counts pairs of readings, including all increments for the long-record models. The tables compare separate tests. Choosing a method based on the smallest observed p-value does not preserve the stated level.

Use `weight=w` for the positive coefficient of the squared products in T. The default is 1.0. This option applies only to `gaussian`, `gaussian_wide`, `levy` and `integrated_levy`. Choose the weight in advance. The Gaussian analytic cutoff would use w in place of the unit offset.

## Choosing a scale from known marginals

A scale a > 0 is admissible if a z is outside 2πℤ for every nonzero jump atom z of either marginal Lévy measure. With jump magnitudes bounded by h > 0, the choice a = π/(2h) suffices. For example, for jumps bounded by 1 in both margins use

```python
import math
result = transport_test(dx, dy, "levy_long_known", input_kind="increments", scale=math.pi / 2, B=999, seed=104)
```

The function checks that the supplied scale is positive and finite. It cannot verify facts about the unknown jump law from the observations. The known-marginal construction gives a deterministic choice even for countably many atoms. It assumes exact marginal information. A scale estimated from the record is outside that guarantee. Empirical centring is used even when the scale comes from known marginals.

## Choosing one location

Our unit jumps admit the choice u = v = 2π/3. This choice still works when the compound Poisson margins have positive rates at every signed value ±1 and ±2 and no other jumps. Each minimum phase distance is 2π/3, so their sum is larger than π. This choice identifies dependence across all couplings of the given margins. With both supports enlarged to include ±3, no single pair can give that guarantee.

```python
import math
a = 2 * math.pi / 3
result = transport_test(dx, dy, "levy_long_single", input_kind="increments", frequency=(a, a), B=999, seed=103)
```

For other supports, compute the two distances using the true marginal jump magnitudes before sampling. If the two distances sum to exactly π, the single-location guarantee fails. In the absence of marginal information, use a universal design, or the moving location below if the moment condition holds. The public interface uses floating-point characters. The exact lattice comparisons in the replication scripts use additional information about how the simulated observations were generated.

## One moving location under a moment condition

For fixed-step increments of a bivariate Lévy process, suppose both margins have finite absolute moments of order 4 + ε for some ε > 0. At sample size m use a = m^(−1/8) and the single location (a, a/log(1/a)). Use the same location for every permutation. The logarithm separates the rates at which the coordinates tend to zero.

```python
from one_point import frequencies
single = transport_test(dx, dy, "levy_long_single", input_kind="increments",
                        frequency=frequencies(len(dx)), B=99, seed=11)
print(single.pvalue)
```

The restriction is on consistency for dependent laws. Calibration under independence follows from permutations of exchangeable increments for any location fixed before looking at the record. If the moment condition is unknown, the two moving locations in `levy_long_shrinking` cover the full class for this statistic.

## Brownian correlations on two nested grids

For the jointly Gaussian Brownian model of Section 6.5, [the experiment for Table S15](two_resolutions.py) compares two preselected rejection regions. Both use the absolute centred change between the two level correlations, standardised by the null scale. Keep the left endpoints for both covariance and variances on each grid. Use the terminal observations for centring as in the paper.

The small-change rule rejects below the 52.5th standard normal percentile (about 0.06271). Its limiting rejection probability is 5% under independence and lies strictly between 5% and 100% for each fixed 0 < |r| < 1. Choose a rule in advance. Combining it with the large-change rule by rejecting for either event raises asymptotic size to 10%. The two-resolution calculation is separate from the local second-difference tests in `transport_test`.
