# Testing independence from one pair of paths

**Elena Boguslavskaya · Paper II · Revision 18**

[Supplement (PDF)](supplement/testing_path_independence_supplement.pdf) · [References](REFERENCES.md) · [Replication instructions](replication/README.md)

In Yule’s experiment, independent paths could have a large sample correlation. Our two counters share every jump time, yet their cross-covariance vanishes at all times. Which products reveal this dependence? What can we learn by reading the counters more often, and what do we gain by watching them for longer?

Here we give the supplementary proofs, experimental designs, code and saved results. In the supplement, unlettered theorem and equation numbers refer to the article. Bracketed citations refer to the supplement’s own bibliography.

## What changed in Revision 18?

At the end of Section 3.3 we ask how often we can detect a common clock from a fixed number of equally spaced readings while controlling false alarms for every independent Lévy pair. We give [bounds for a finite grid](supplement/testing_path_independence_supplement.pdf#page=3) and explain [what remains open](supplement/testing_path_independence_supplement.pdf#page=49).

In Table 2 and the conclusion we clarify why moving the positive pair matters when the shared process and both noises are Cauchy. For the single-pair test with $m$ increments we use $(a_m,a_m)$ with $a_m=m^{-1/8}$. At 512 increments we rejected in 306 of 5,000 trials (6.12%). As we recalculate the pair for larger samples, the power tends to one. If we hold both frequencies fixed at $512^{-1/8}$, the limiting power is 6.651%. We derive both limits in [Supplement D.3](supplement/testing_path_independence_supplement.pdf#page=17).

We reproduced the [finite-grid bounds](replication/counter_bounds_results.txt) and the [moving-frequency experiment](replication/moving_pairs_results.txt). The numerical results and programs are unchanged.

## Two results to look for

In Theorem 4.4 we count the [values required for a fixed list of comparisons](replication/GUIDE.md#counting-the-characteristic-function-values). If we obtain the marginal values ourselves, the minimum is twelve for both unrestricted and Cartesian lists. In the first design we use six joint and six marginal values. In the second we use eight joint and four marginal values. Section C.2 of the supplement explains when an eight-location grid requires a thirteenth value.

For Brownian paths we ask whether an unusually small change in correlation can reveal dependence. Theorem 6.8 and Section E.5 of the supplement give the two limiting rejection probabilities with left endpoints throughout. The small-change rule has power strictly above its asymptotic level of 5% at every fixed nonzero correlation of magnitude below one, but its limiting power remains below one. [Table S15 and its paired comparisons](replication/two_resolutions_results.txt) use the same observations for the two rules in panel (b).

In Section A.3 we show what can change if the marginal laws of the two counters are known. Section I collects the open questions.

## Find a result

- The [table index](replication/TABLES.md) connects article Tables 1–3 and supplementary Tables S1–S16 to the programs and archived results.
- The [experiment guide](replication/EXPERIMENTS.md) gives the designs, random seeds and additional comparisons.
- The [usage guide](replication/GUIDE.md) explains how to choose a test and prepare observations. It includes worked examples and guidance on rounded data.
- The [article bibliography](REFERENCES.md#article) lists 45 works and the [supplement bibliography](REFERENCES.md#supplement) lists 13. Four appear in both.

## Check the replication package

The programs generate all observations locally. From the repository root, create a Python environment, install the pinned NumPy version and check the archived results and tests.

```sh
cd replication
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B reproduce.py --check
```

To regenerate all 20 outputs, run `python3 -B reproduce.py` in the same directory. The [replication instructions](replication/README.md) explain how to run individual experiments and compare results.

## Build the supplement

Keep the [LaTeX source](supplement/testing_path_independence_supplement.tex) and [article-labels.tex](supplement/article-labels.tex) together. The labels supply cross-references to the article. From the repository root, run pdfLaTeX three times to resolve the references.

```sh
cd supplement
pdflatex testing_path_independence_supplement.tex
pdflatex testing_path_independence_supplement.tex
pdflatex testing_path_independence_supplement.tex
```
