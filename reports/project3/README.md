# Project 3 report

Authors: Fei GAO and Jiongxu CHEN.

[Read the PDF](report.pdf) or edit [the LaTeX source](report.tex).
The report uses the official CVPR camera-ready template: eight pages of main text and one page of references.

## Build

From this directory, with a standard LaTeX installation:

```bash
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

The figures and citation definitions needed to compile are included. The official template is from https://github.com/cvpr-org/author-kit . The bibliography style file is preserved for future BibTeX editing; the current source contains its bibliography directly.

## Contents

The report covers fixed stereo and coverage-aware selection, native NYUv2 metric baselines, framewise/video depth comparison, global scale calibration, and C/C-v2 boundary ablations. It retains both measured benefits and limitations; calibration and local refinement are evaluated independently.

Baseline image panels are existing experiment visualizations. Pipeline and summary plots illustrate the documented protocols and result tables. Close-ups use LaTeX trim/clip so the original numerical display values are unchanged.

The existing scientific implementation remains in `../../pipelines`, `../../src`, and `../../configs`. No foundation-model training is performed: model inference, development calibration, and non-learned refinement are separate stages. See the repository README and existing Step documentation for their commands.
