# ESE 5420 final paper

This directory contains the reconstructed manuscript by Xin Tu and Ray Lin. It uses the unmodified [official NeurIPS 2026 style](https://neurips.cc/Conferences/2026/CallForPapers) in preprint mode to show the authors. The author-kit archive SHA-256 is `82473931e3ef710fcd3f4a8cd4119b9de32e56825f90f9e5a6d55f2d01b817d9`.

## Build

Run from this directory inside the repository so the two vector PDFs resolve under `../results/test/`. The source uses standard LaTeX packages and BibTeX. The delivered PDF was built with Tectonic 0.17.0 and its standard TeX bundle.

```sh
cd paper
build_dir="$(mktemp -d)"
tectonic --outdir "$build_dir" main.tex
cp "$build_dir/main.pdf" paper.pdf
```

With a TeX Live installation, `latexmk -pdf -jobname=paper main.tex` is the equivalent build command. The first-page preliminary video field is a placeholder for the authors' URL.

## Sources and revision record

- The six-page [source manuscript](../Bike_Rental_Forecast_paper.pdf) supplied the section sequence, model comparison, gap decomposition, detailed error analysis, limitations, figures and bibliography. Contributions and Acknowledgements were copied verbatim, with line wrapping set by LaTeX. All original works remain cited. The original dataset attribution now has a distinct UCI entry.
- The [audit](../FINAL_PROJECT_AUDIT.md), [frozen configuration](../frozen_config.json), [validation summary](../results/validation/combined.json), and [test summary](../results/test/test_results.json) establish the revised experiment. The tables use the audit's reproduced validation estimates and the validated test JSON. The pooled log-C+ validation estimate is 49.053734 in the audit replay and 49.062207 in the uploaded snapshot. The 0.008472 difference and associated small interval differences are recorded in the audit. The winning configuration and its one-decimal MAE agree. The earlier checkpoint metrics are historical.
- The revised text separates unweighted, unclipped fold/seed scores for selection from clipped pooled CV MAE and held-out test MAE. It reports the cumulative shares to two decimals and the narrow seven-day lower endpoint to three. The eight test MAEs agree with the original paper at its displayed precision. The overnight comparison explicitly averages the six hour-specific MAEs.
- The gap is attributed to successive configurations. A to B also introduces ridge regularization, and B+ to log-B+ also changes the selected penalty. The interval discussion documents independent seed draws per MLP, paired dates, the seven-day sensitivity, and the limits of claims about equivalence or significance. The manuscript clarifies the availability of observed weather inputs and the evidence limit on the historical first test score.
- The narrower-grid historical selection claim has been replaced by an explicitly descriptive reference-model sensitivity comparison using the verified test results. A separate training rerun was unnecessary for manuscript verification. The two diagnostics retain the repository's existing vector graphics.

## Verification

The PDF has six manuscript pages and one References page. The build resolved all citations and cross-references. Each page was rendered and inspected, including equations, table widths, figure labels, and the first-page author and video block. The official layout emits a harmless underfull vertical-box notice on the figures page. No overfull boxes were reported. The source PDF, experiment files, and audit report were checked against their pre-build SHA-256 hashes.
