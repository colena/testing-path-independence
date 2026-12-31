# Testing independence from one pair of paths

**Elena Boguslavskaya · Paper II · Revision 18 · Replication package**

Suppose two signed counters share a Poisson clock. On a fixed interval the clock may stay silent, however often we look. With a longer record we can ask how often the counters move together. The scripts in this directory let you reproduce both experiments and the comparison with dependent Gaussian observations. They generate their own data.

[Find a result in the paper](TABLES.md) · [Study the designs, seeds and additional results](EXPERIMENTS.md) · [Use the tests on your own data](GUIDE.md) · [References](../REFERENCES.md)

## Reproduce the results

Run these commands from this directory. The reference environment used CPython 3.9.6, NumPy 2.0.2 and macOS on Apple silicon. The scripts use only NumPy and the Python standard library. To reproduce the reference environment, use a matching Python interpreter and install the pinned NumPy version in an isolated environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B reproduce.py
```

Allow several minutes for the full suite. For a quick installation test run `python3 -B reproduce.py --check`.

The full command checks the archived files against [results.sha256](results.sha256), runs the doctest and unit tests, then regenerates all 20 outputs. Each run creates a fresh directory under `reproduced/` containing the generated text, one log per program, any differences and a summary. Reference files stay unchanged. The command returns a nonzero exit status for any failure or difference, including a changed version string. For strict comparison, preserve the line endings of the archived files.

| Task | Command |
| --- | --- |
| Quick check of reference hashes, doctest and unit tests | `python3 -B reproduce.py --check` |
| List experiment names and output files | `python3 -B reproduce.py --list` |
| Verify the finite-grid enclosures only, after checks | `python3 -B reproduce.py --only counter_bounds` |
| Replay the counters and compare observed misses | `python3 -B reproduce.py --only experiments diagnostics` |
| Compare large and small changes in Brownian correlations on the same paths | `python3 -B reproduce.py --only two_resolutions` |
| Run all programs with up to four simultaneous workers | `python3 -B reproduce.py --jobs 4` |

Use `--output PATH` to change the parent of the run directory. The default is one worker. Parallelism is across independent scripts and can require substantially more memory. After installation, reproduction requires no network access.

## Verification of revision 18

The runner prints each completed comparison, then writes and verifies the complete `summary.log` at the end of the run. The checks verified the SHA-256 digests of all 20 archived outputs. The doctest and all 99 unit tests passed. We regenerated the finite-grid bounds and the moving-frequency results. Both outputs matched the archived files byte for byte. The `--check` option leaves the archived results in place and skips the simulation runs.

## Read the results

- [Fixed interval](results.txt) reports 3,138 rejections in 5,000 shared-clock trials, including 86 in 1,847 trials with no jump. The 3,052 rejections among 3,153 trials with at least one jump answer a different, conditional question. [Diagnostics](diagnostics.txt) isolates the missed jumps. The weight-two comparison is exploratory. The [finite-grid bounds](counter_bounds_results.txt) delimit the best power for the counters in Section 3.3. The exact optimum for a given grid remains an open question.
- [Longer records](moving_pairs_results.txt) compare fixed and moving Fourier locations. For the shared Cauchy example with β = 1, the positive moving location alone rejected in 6.12% of 5,000 trials at 512 increments. We recalculate the frequency as the number of increments grows. With this rule the power tends to 100%. If we instead hold both frequencies at the value used for 512 increments, the limiting power is 6.651% (Supplement D.3). The saved controls and paired comparisons show what changes when the second sign is included.
- [Gaussian paths](efficiency_results.txt) compare methods using the same times within each design. With 86 adjacent levels we reweight 84 second differences. With 252 spaced levels we can form 251 returns, including those across gaps. [Adjacent-rank calibration](fixed_stride_results.txt) explains the effect of the variance correction.
- [Brownian levels on two grids](two_resolutions_results.txt) compare two rejection regions for the same absolute standardised change in correlation. Panel (b) of Table S15 uses left endpoints throughout. At correlation 0.90 the small-change rule rejects 2,101 times in 20,000 trials and the large-change rule 26 times. Under independence their rates on these grids are 4.670% and 5.230%, respectively.

The rank experiments use **99 permutations at 5%**. The public function defaults to **999**. Use the experiment scripts to reproduce the shared random streams. The Gaussian efficiency and two-resolution comparisons use analytic cutoffs. Rounding differences, library versions and random number implementations can affect results, including exact ties. Inspect the saved `.diff` files before interpreting a mismatch.

## Numerical assumptions

Prefer independently resolved increments. Differencing rounded levels may create apparent dependence, even for independent paths. The ordinary level interface declines floating-point levels by default. For unit-weight, fixed-interval Lévy paths recorded once by rounding to nearest, a separate conservative rank bound is available. See the [input contract and worked examples](GUIDE.md#numerical-resolution-and-direct-inputs) and [rounding experiment](near_drift_results.txt).

The two lines labelled `Table 5` in [one_point_results.txt](one_point_results.txt) give fixed-scale calculations for the common Cauchy example in article Table 2. The [table index](TABLES.md) distinguishes these calculations from the moving-location experiment.

## Citation

Please cite Elena Boguslavskaya, *Testing independence from one pair of paths*, Paper II, revision 18. Identify the experiment by its script name and include the release or commit of the [replication package](https://github.com/colena/testing-path-independence) that you used.
