# Testing independence from one pair of paths

**Elena Boguslavskaya**

[Supplement (PDF)](supplement/testing_path_independence_supplement.pdf) · [References](REFERENCES.md) · [Replication instructions](replication/README.md)

If two counters share a clock, how much can we learn by reading them more often? What changes if we observe them for longer? The article studies both sampling schemes for a single pair of paths. This repository contains the supplementary proofs, numerical experiments and Python implementation.

## Find a result

- The [table index](replication/TABLES.md) connects article Tables 1–3 and supplementary Tables S1–S16 to the programs and archived results.
- The [experiment guide](replication/EXPERIMENTS.md) gives the designs, random seeds and additional comparisons.
- The [usage guide](replication/GUIDE.md) explains how to choose a test and prepare observations. It includes worked examples and guidance on rounded data.
- The [article bibliography](REFERENCES.md#article) lists 42 works and the [supplement bibliography](REFERENCES.md#supplement) lists 13. Four appear in both.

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
