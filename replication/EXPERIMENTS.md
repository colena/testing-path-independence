# Experimental designs and additional results

[Replication instructions](README.md) · [Current article and supplement](TABLES.md) · [User guide](GUIDE.md)

Use `python3 -B reproduce.py --list` to find each program and its output. Run one experiment with `python3 -B reproduce.py --only NAME` using the script name without `.py`. Row numbers identify the random streams inside the code. They are stable across paper revisions. PCG64 is NumPy’s random bit generator. In the saved output, `pp` denotes percentage points.

## The two observation schemes

The rank experiments use 99 permutations, random tie breaking and a 5% level. The standard run uses 5,000 trials per setting unless otherwise indicated. For the fixed-interval and long-record comparisons in [`experiments.py`](experiments.py) the observation and permutation streams use PCG64 with seeds [20261215, row, 0] and [20261215, row, 1]. On [0, 1], rows 0–2 use the corrected square and cube of Brownian drivers on 4,096 cells. Rows 3–4 use independent or shared signed Poisson clocks on 128 cells. Rows 5–9 instead use 128 unit-length increments of counters, Brownian paths or processes with a Cauchy component. Row 6 is run twice to double the second coordinate on exactly the same observations. Within a scenario the scores share all draws, including tie breakers. For N trials the Monte Carlo standard error of a percentage is 100√(p(1−p)/N) with p the fraction rejecting. For a difference in percentage points use 100 times the sample standard deviation of the paired indicator differences divided by √N. A simulated 100% rejection rate has a zero plug-in standard error and does not imply perfect power.

## What changes as we observe the paths more often or for longer?

- [`diagnostics.py`](diagnostics.py) replays the common-clock trial in row 4 using integer scores. Of 101 misses in records with a common jump, 94 come from opposite products in two cells. Weight two was selected after inspecting this mechanism. The script computes both conditional miss probabilities, the cancellation and continuous power bounds, Gaussian rank and cutoff powers and the two fixed-zero limits for purely discrete alternatives. For the Gaussian calibration experiment it uses PCG64 seeds [20261215, 123, n, round(100 H), k]. Independent and local alternatives share innovations and random ranks. The adjacent rule is a diagnostic for serial dependence.
- [`gaussian_windows.py`](gaussian_windows.py) uses [20261215, row, n, k] for the two Gaussian windows. Rows 90–95 run H = 0.5, 0.75 and 0.95, alternating r = 0 and 0.25. Each trial samples both designs from the same underlying paths. Deleting the higher labels from a uniform permutation preserves uniformity on the smaller set.
- [`moving_pairs.py`](moving_pairs.py) uses [20261215, row, m, k] for the moving-location experiment. Rows 80–85 use symmetric stable noises with β = 1, 1/2 and 1/4, with independent controls on even rows. The script integrates the moving positive-sign limit at β = 1/2 and calculates the variance ratio at four record lengths. The first lines of the output give theoretical limits. Later blocks give finite-sample rejection counts.

Here k = 0 generates observations and k = 1 generates the permutations and the tie breaker. Comparisons within a setting use the same random draws. Counts and discordances are saved alongside percentages.

## A closer look at calibration and finite precision

- [`counter_bounds.py`](counter_bounds.py) checks the initial lower and upper power bounds for signed counters using rational intervals and geometric remainder bounds. `diagnostics.py` applies the two parity rules on the same 5,000 records and tie variables as row 4 of `experiments.py`. Each rejected 3,234 times and the two rules agreed on every record.
- [`fixed_stride.py`](fixed_stride.py) produces the Gaussian adjacent-rank limits and simulates the corrected test. It uses PCG64 with [71431, round(100 H)] for 10,000 trials per H in batches of 100. It shares the same Gaussian innovations, permutations and tie breaker across every comparison. Its output prints the r = 2/√m pair before the r = 2/√n pair. Read the output labels before comparing powers at different signal strengths. Calibration is asymptotic. The corrected size at H = 0.95 was 4.45%.
- [`shrinking_scales.py`](shrinking_scales.py) compares aₘ = m^(−1/8) and m^(−1/4) on the same records in the shrinking-scale experiment. The PCG64 keys are [20261215, 90 + shared, m, k] with k = 0 for data and k = 1 for ranks. Each counter has rate two. Both coordinates receive independent Cauchy noise of scale 1/5. The simulations address one particular law. The lower-bound proof uses a law constructed for a given sequence of scales.
- [`precision_diagnostics.py`](precision_diagnostics.py) reproduces the numerical failure with unchecked rounded readings and checks the revised behaviour. It also compares direct readings to levels for simulated integer controls. See [the precision guide](GUIDE.md#numerical-resolution-and-direct-inputs). The ordinary API now refuses floating levels unless the user explicitly assumes resolution. For fixed-interval Lévy paths recorded by one rounding to nearest the certified bound is available.
- `test_revision7.py` checks the normal powers, variance factors, adjacent test interface against direct matrix calculations, rational bounds, parity rule and the scale experiments. `test_precision.py` contains the input and rounding regressions.
- [`near_drift.py`](near_drift.py) uses 1,000 pairs with 2,002 cells per jump magnitude, PCG64 seed 36233 for each magnitude and rank seeds 0–999. Jump sizes are 2⁻⁴⁹, 2⁻⁴⁵ and 2⁻⁴⁰ in the presence of a unit drift. The script rounds each exact level once and records decisions under the earlier screen, on independently computed increments and with the certified bound. The shared-clock control reuses the first trajectory. See [the detailed counts](near_drift_results.txt).

## Brownian levels on two grids

Run `python3 -B reproduce.py --only two_resolutions` for Table S15. In panel (a) [`two_resolutions.py`](two_resolutions.py) compares left and mixed endpoint conventions on the same 20,000 independent Brownian pairs per grid. We use PCG64 with seed 728011 + n. Both decisions use large absolute changes.

For panel (b) we draw 20,000 fresh pairs X, W with seed 728013, in batches of 100 at n = 1,024. We keep the same X, W for r = 0, 0.25, 0.50, 0.75 and 0.90, and form Y = rX + √(1 − r²) W. We use left endpoints for covariance and variances. We compare |Z| above the 97.5th standard normal percentile with |Z| below the 52.5th percentile. Both use the null scale. The [output](two_resolutions_results.txt) reports paired differences in percentage points, small minus large, with standard errors from the within-pair differences. These are separate 5% asymptotic tests. Their finite-grid null rates can differ.

To estimate the limiting probabilities, we replace the time moments in the variance ratio V by their coarse-grid counterparts. For the small-change rule we average 2Φ(c/√V) − 1, evaluated with the error function, with c = Φ⁻¹(0.525). The true-scale check uses the large-change cutoff and requires the unknown r. [`test_two_resolutions.py`](test_two_resolutions.py) checks the endpoint algebra, rational bounds for the upper-tail inequalities, the small-change boundary and calibration, and the tangent bound at representative variances.

## Local Gaussian efficiency

Run `python3 -B reproduce.py --only efficiency` to execute [`efficiency.py`](efficiency.py). The archived [`efficiency_results.txt`](efficiency_results.txt) records counts, rejection percentages, paired standard errors for the change from the first to the last method and the limiting normal powers. Each row uses 20,000 pairs, n = 65,536 and m = 84. The spaced simulation uses PCG64 seed 728012 and batches of 200. The adjacent simulation uses PCG64 seed pair (728014, round(100 H)) and batches of 100. Each design reuses the same underlying Gaussian draws across hypotheses and methods within a setting. All cutoffs are analytic and asymptotic. Adjacent tests use 86 levels and spaced tests 252. Only the spaced all-returns benchmark assumes a known Brownian model.

## Discretisation and a single moving location

- `counter_bounds.py` gives rational enclosures for the original parity rule, the improved test `enhanced_test` on exact integer increments, the upper bound, and the second-order approximation. The enhanced test assumes 4/n ≤ α and a separate uniform random number for randomisation. Every power labelled as a lower bound is attained by the specified rule. The optimum is bracketed. [`counter_bounds_results.txt`](counter_bounds_results.txt) includes n = 80, 128, 256, 512 and 1024 for rate one and α = 0.05. Divide the last two integers in each row by 10⁸ to bound n³ times the signed approximation error.
- [`one_point.py`](one_point.py) compares the single location (a, a/log(1/a)) with the pair (a, ±a), a = m^(−1/8), on unit increments of rate-one counters plus independent Brownian noise of standard deviation 0.2. For input increments use `transport_test(dx, dy, 'levy_long_single', input_kind='increments', frequency=one_point.frequencies(len(dx)), B=99, seed=20261215)` with `transport_test` imported from `transport_path_test`. The sufficient moment assumption is the existence of both marginal moments of order 4 + ε for some ε > 0. The two-point rule also covers heavier tails. The script checks the β = 1 fixed-scale limits for a common Cauchy component. The two output lines labelled “Table 5” refer to the Cauchy example in article Table 2. Output in [`one_point_results.txt`](one_point_results.txt) includes paired standard errors and discordant counts. The 5,000 replications per setting use PCG64 seeds [20261215, 106+shared, m, key] with 0 for observations and 1 for ranks and common tie-breaking uniforms. Both designs use the same permutations. Batches have 12 records, except the final partial batch.
- `test_levy8.py` checks both certificates, the enhanced conditional level and gain by exhaustive enumeration on small grids, the characteristic function formula, the fixed-scale power limits, reproducibility and implementation against direct empirical discrepancies.

```sh
python3 -B reproduce.py --only counter_bounds one_point
python3 -B -m unittest -q test_levy8
```

## Why can one sign fail on a lattice?

Run [`lattice_experiments.py`](lattice_experiments.py) for 5,000 trials at each combination of 32, 128 and 512 unit increments and the three laws. PCG64 uses [20261215, row, m, stream]. Rows 10, 11 and 12 denote independent clocks, a common clock with independent signs, and a common clock with the cancelling sign correlation `RHO` defined in [the script](lattice_experiments.py). Jump magnitudes are 2π and 2π/√2. Streams 0, 1 and 2 generate the net counts, ranks including tie breaking, and independent scale A uniform on [1, 2]. Each trial shares data, permutation orders and tie breaker across the four scores. The output includes paired differences and discordant counts.

The four-location design uses the two complete blocks for 1 and √2. Five adds (√3, √3) and six also includes (√3, −√3). Using the known lattice, this script handles the first four terms as exact zeros using the algebra of the jump sizes. Computing their phases from floating-point levels would introduce artificial differences between tied scores. The fifth empirical contribution is always evaluated, including under population cancellation. The random block (A, ±A) is also evaluated directly. For general observations see the [user guide](GUIDE.md). The random model in that interface uses a single random generator for both scale and ranks. The simulation uses separate streams so all four scores receive identical permutations.

## Known marginal laws and Cartesian designs

Run [`design_experiments.py`](design_experiments.py) for 18 scenarios with 5,000 trials each, 99 permutations and a nominal 5% level. Each model uses 32, 128 and 512 increments and PCG64 seeds [20261215, row, m, stream]. Streams 0 and 1 generate observations and permutation ranks with one shared tie breaker. The saved output gives raw counts, percentages, Monte Carlo errors, paired contrasts, discordant counts and population discrepancies. All five procedures per row use exactly the same record and permutations.

- Rows 13–15 have step 1/4. Each marginal consists of standard Brownian motion plus a rate-one clock with fair jumps ±1. The null uses independent drivers. Under dependence the jump times coincide, and Brownian correlation is either zero or 4/π². The two single-sign columns are deliberate comparisons. The block uses scale π/2. The six and eight columns use the fixed designs.
- Rows 16–18 have unit steps and jump magnitude 4π on both coordinates. Rows 17 and 18 share a clock, with sign correlation zero or (1 − cos(4π√2))/(1 + cos(4π√2)). The first three columns use the truncated grid, seven effective locations and the full eight. The first six terms vanish algebraically. The seventh is evaluated empirically even at its population zero. The last two columns use the universal six and a known block at 1/8.
- The fast score routines use direct centred products for continuous increments and contingency tables for the lattice. Unit tests check every column against raw empirical characteristic functions and check the population formulas against the jump and Gaussian exponents. Incomplete designs illustrate failure of population identification. Their ranks can still reject under dependence.

## Interpolation, residues, known jumps and large scales

Each experiment uses unit increments at m = 32, 128 and 512, with 5,000 trials per law and length. PCG64 is seeded by [20261215, row, m, stream]. Stream 0 generates the data and stream 1 generates permutation orders and the common tie breaker. Each comparison uses paired decisions. Across the four experiments there are 24 scenarios and 120,000 trials. The first law in each pair of rows is independent and the second is dependent.

| Experiment | Rows | Files and design |
| --- | --- | --- |
| Five locations | 28–29 | [`interpolation_experiment.py`](interpolation_experiment.py) and [`interpolation_results.txt`](interpolation_results.txt). Each joint mark is one of ±(2π,y) for y in {1,2,3,−4}, with the sign on both coordinates. Four of five unpaired discrepancies cancel in the population by the interpolation identity. Only the constant character at (1,1) makes an empirical contribution identically zero in this list. The benchmark also omits the two constant-character terms of the universal six. |
| Residues | 30–31 | [`grid_classification.py`](grid_classification.py) and [`grid_classification_results.txt`](grid_classification_results.txt). Equal and opposite residues in two eight-location products. The grid with opposite residues and the complete grid have identical scores for all permutations on this lattice. The experiment uses this fact and preserves the fluctuating positive-sign term. |
| Known jumps | 32–33 | [`pure_jump_scale.py`](pure_jump_scale.py) and [`pure_jump_scale_results.txt`](pure_jump_scale_results.txt). The margins have rate one and uniform jumps in {±1,±2,±3}. Under dependence only jumps of magnitude three share a clock, with identical signs. The script uses exact integer coefficients in the field generated by √3 to rank the scores at π/6. The specialised integer routine is limited to m ≤ 512. |
| Large scales | 34–35 | Same files as the known jumps experiment. Brownian correlations 0 and 0.6. Compare scales 1, uniform on [1,2], m and uniform on [m,m+1]. Streams 2 and 3 give the two independent uniform scales, once per record. A fresh scale at each permutation would define a different procedure. |

The unit tests check the empirical scores against raw complex exponentials, the population values against the joint and marginal exponents, and the treatment of ties. The public function can take resolved increments directly. The simulation routines can exploit the exact lattice of their own models, which cannot in general be inferred from rounded paths.

## Simulations and numerical certificates

These three scripts use PCG64 with [20261215, row, m, stream], where stream 0 draws observations and stream 1 draws common permutations and the shared tie breaker. The first row in each consecutive pair is the independent control with identical marginal laws. Each row and record length uses 5,000 trials, 99 permutations and level 5%.

| Experiment | Rows and step | Construction |
| --- | --- | --- |
| Six jumps | 70–71, unit steps, m = 32, 128 | [`six_jumps.py`](six_jumps.py) fixes five radical frequency pairs and solves for a probability law on three ordinates at first coordinate 44π. Reflection gives six jumps. The interval calculation proves that a zero lies within 10⁻¹² of the printed decimal vector in maximum norm. Simulation uses the centre converted to binary64. The script compares the original list, the list augmented by one sign and the universal six. |
| Sign threshold | 60–63, step 1/3, m = 128, 512 | [`margin_threshold.py`](margin_threshold.py) compares (a,a) and (a,±a) with a = 2π/(M+1) for M = 2 and 3 jump magnitudes. The script and archived output use H for this count. Only unit jumps share a clock under dependence. Both signs have exact ranks through integer arithmetic with twelfth roots. A separate enumeration at (2π/3,π/2) verifies the common-rate bound for M = 3. |
| No blocks | 50–51, unit steps, m = 32, 128, 512 | [`block_free.py`](block_free.py) compares a seven-location subset, the eight-location design and the nine-location product. Common jump magnitudes are 4π and 2π/√2, with a further independent second-coordinate clock of magnitude π/√2 under both laws. The script checks comparisons closer than 10⁻¹² against integer Laurent coefficients. It stops on an unresolved comparison. |

The deterministic parts can be run separately without any random draws.

```python
from six_jumps import certify, D
from margin_threshold import rate_certificate

residual, correction, contraction = certify()
print(residual / D, correction / D, contraction / D)
zeros, rows, rate = rate_certificate()
print(len(zeros), rows, rate)  # 12 [-3, 3] 1/3
```
