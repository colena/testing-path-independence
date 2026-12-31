# From the paper to the results

[Setup and verification](README.md) · [Designs and seeds](EXPERIMENTS.md) · [Using the procedures](GUIDE.md) · [Supplement (PDF)](../supplement/testing_path_independence_supplement.pdf) · [References](../REFERENCES.md)

These are the table numbers in revision 18 of *Testing independence from one pair of paths*. The programs print the data used to typeset the tables. For instance, to check the first two tables of the paper and the decomposition of missed jumps, run

```sh
python3 -B reproduce.py --only experiments diagnostics moving_pairs
```

The saved files include more digits, controls and sample sizes than the printed tables. The row numbers below identify the simulation streams. Multiply a rate on the unit scale by 100 for a percentage. Differences and their paired standard errors are in percentage points. For the proofs of the theoretical values, see the indicated sections of the paper and supplement.

## Article

| Where | What to compare | Program | Saved output |
| --- | --- | --- | --- |
| 1 · p. 27 | Rows 3–4 for the counters and 0–2 for the transformed Brownian paths. Row 4 splits the 3,138 rejections into 86 with a silent clock and 3,052 with at least one ring. The second program explains the missed rings and compares the parity rule. | [`experiments.py`](experiments.py)<br>[`diagnostics.py`](diagnostics.py) | [`results.txt`](results.txt)<br>[`diagnostics.txt`](diagnostics.txt) |
| 2 · p. 28 | Rows 80–85 at m = 512. Even rows use independent drivers and odd rows a shared driver. For each $m$ we set $a_m=m^{-1/8}$. The first column uses $(a_m,a_m)$ alone, the second adds $(a_m,-a_m)$ and the third uses six fixed pairs. The theoretical row comes from Proposition D.2 and the calculation at the top of the output. | [`moving_pairs.py`](moving_pairs.py) | [`moving_pairs_results.txt`](moving_pairs_results.txt) |
| 3 · p. 29 | Use H = 0.50 and h = 0, 1, 2. In each panel compare the last and first simulated columns on the same observations. We use 251 returns from 252 spaced levels. In the adjacent panel we reweight the same 84 second differences formed from 86 levels. | [`efficiency.py`](efficiency.py) | [`efficiency_results.txt`](efficiency_results.txt) |

The unnumbered table in Section 4 summarises the analytical results. The adjacent-rank comparisons preceding Table 3 come from S12 and S14. Both use different draws from the analytic-cutoff experiment in Table 3.

## Supplement

| Where | What to compare | Program | Saved output |
| --- | --- | --- | --- |
| S1 · F.1 | Group the shared-clock records by jump count, cell and sign. Weight two was chosen after examining the misses. | [`diagnostics.py`](diagnostics.py) | [`diagnostics.txt`](diagnostics.txt) |
| S2 · F.2 | Finite-grid bounds and error of the expansion. Use the denominators in the output and round the interval endpoints outwards. | [`counter_bounds.py`](counter_bounds.py) | [`counter_bounds_results.txt`](counter_bounds_results.txt) |
| S3 · F.3 | Drift with small jumps. The second program supplies the accompanying precision checks for observations rounded before differencing. | [`near_drift.py`](near_drift.py)<br>[`precision_diagnostics.py`](precision_diagnostics.py) | [`near_drift_results.txt`](near_drift_results.txt)<br>[`precision_diagnostics.txt`](precision_diagnostics.txt) |
| S4 · G.1–G.2 | Rows 5–9. Compare six and eight locations with the moment test where applicable. Row 6 includes a repeat after rescaling the second coordinate. | [`experiments.py`](experiments.py) | [`results.txt`](results.txt) |
| S5 · G.3 | At the tuned correlation the discrepancy vanishes at (√3, √3). Adding (√3, −√3) gives 5,000 rejections at m = 128. Compare the random block on the same data. | [`lattice_experiments.py`](lattice_experiments.py) | [`lattice_results.txt`](lattice_results.txt) |
| S6 · G.5 | Complete a Cartesian product and compare the result with a scale chosen from the jump magnitude. | [`design_experiments.py`](design_experiments.py) | [`design_results.txt`](design_results.txt) |
| S7 · G.8 | Given compound Poisson marginals. The second program computes the limiting power at the two fixed zeros discussed in D.2. | [`pure_jump_scale.py`](pure_jump_scale.py)<br>[`diagnostics.py`](diagnostics.py) | [`pure_jump_scale_results.txt`](pure_jump_scale_results.txt)<br>[`diagnostics.txt`](diagnostics.txt) |
| S8 · G.10–G.11 | Six jump vectors concealing five prescribed locations. The program verifies the interval bounds before the simulations. | [`six_jumps.py`](six_jumps.py) | [`six_jumps_results.txt`](six_jumps_results.txt) |
| S9 · G.12 | Compare a single sign and both signs at M = 2 and M = 3 jump magnitudes (labelled H in the archived output). The second program gives the fixed-zero comparison. | [`margin_threshold.py`](margin_threshold.py)<br>[`diagnostics.py`](diagnostics.py) | [`margin_threshold_results.txt`](margin_threshold_results.txt)<br>[`diagnostics.txt`](diagnostics.txt) |
| S10 · G.14 | Two speeds at which the pair of locations approaches zero. | [`shrinking_scales.py`](shrinking_scales.py) | [`shrinking_scales_results.txt`](shrinking_scales_results.txt) |
| S11 · G.15 | For the noisy counters both the number and the positions of the frequencies change. The separate example of cancellation in G.15 is an analytical calculation. The paired difference in the saved file is two minus one. | [`one_point.py`](one_point.py) | [`one_point_results.txt`](one_point_results.txt) |
| S12 · H.1 | Use the rank counts in the first file divided by 5,000. The limiting adjacent rank percentages are in the second file under “rank size %”. | [`diagnostics.py`](diagnostics.py)<br>[`fixed_stride.py`](fixed_stride.py) | [`diagnostics.txt`](diagnostics.txt)<br>[`fixed_stride_results.txt`](fixed_stride_results.txt) |
| S13 · H.1 | Paired comparison of the two observation windows. | [`gaussian_windows.py`](gaussian_windows.py) | [`gaussian_windows_results.txt`](gaussian_windows_results.txt) |
| S14 · H.2 | Adjacent ranks before and after correction on the same draws, 10,000 trials per row. | [`fixed_stride.py`](fixed_stride.py) | [`fixed_stride_results.txt`](fixed_stride_results.txt) |
| S15 · H.3 | Panel (a) changes covariance endpoints on the same independent paths. Panel (b) uses fresh paths and left endpoints throughout. At r = 0.90 we reject 26 times for large changes and 2,101 times for small changes in the same 20,000 trials. The paired differences are small minus large in percentage points. See also [`test_two_resolutions.py`](test_two_resolutions.py). | [`two_resolutions.py`](two_resolutions.py) | [`two_resolutions_results.txt`](two_resolutions_results.txt) |
| S16 · H.4 | All H values and the limiting columns for the comparison in article Table 3, with 20,000 trials per row. | [`efficiency.py`](efficiency.py) | [`efficiency_results.txt`](efficiency_results.txt) |

## Results discussed without a full table

| Where | What to compare | Program | Saved output |
| --- | --- | --- | --- |
| G.4 | Both relative signs for known marginals. | [`design_experiments.py`](design_experiments.py) | [`design_results.txt`](design_results.txt) |
| G.6 | Interpolation at five locations. | [`interpolation_experiment.py`](interpolation_experiment.py) | [`interpolation_results.txt`](interpolation_results.txt) |
| G.7 | Cartesian products of equal size with different separating properties. | [`grid_classification.py`](grid_classification.py) | [`grid_classification_results.txt`](grid_classification_results.txt) |
| G.9 | Brownian increments with r = 0 and 0.6, rows 34–35. Compare fixed and increasing frequencies. | [`pure_jump_scale.py`](pure_jump_scale.py) | [`pure_jump_scale_results.txt`](pure_jump_scale_results.txt) |
| G.13 | Seven, eight and nine locations with one sign at each pair of magnitudes. | [`block_free.py`](block_free.py) | [`block_free_results.txt`](block_free_results.txt) |
| G.16 and D.3 | The remaining record lengths, both single signs, the fixed pair and variance ratios. The second output includes the calculation holding the positive location fixed. | [`moving_pairs.py`](moving_pairs.py)<br>[`one_point.py`](one_point.py) | [`moving_pairs_results.txt`](moving_pairs_results.txt)<br>[`one_point_results.txt`](one_point_results.txt) |

The two lines labelled “Table 5” in [one_point_results.txt](one_point_results.txt) refer to the Cauchy example in article Table 2. Those two lines hold the scale fixed while the number of observations increases. For the moving-location limit in Table 2 use `moving_pairs.py`.
