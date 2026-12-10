# Monocular Metric Depth and Video Consistency

This project compares classical stereo, framewise relative depth, native metric depth, and video depth, and investigates global scale calibration and edge-aware refinement. The code is organized by task. Evaluation protocols, commands, and result analyses are documented below.

## Tasks and Entry Points

| Task | Scope | Documentation |
|---|---|---|
| Environment and resources | Pinned upstream versions, two isolated environments, datasets, and checkpoints | [Step 0](docs/step0.md) |
| Part 1A | Middlebury BM/SGBM, prediction errors, and valid coverage | [Step 1](docs/step1.md) |
| Part 1B | Framewise DA-V2-S relative depth, video diagnostics, and NYUv2 scale alignment | [Step 2](docs/step2.md) |
| Part 2A | Depth Pro/UniDepthV2-S metric depth and scale/boundary analysis | [Step 3](docs/step3.md) |
| Part 2B | Offline VDA relative depth and matched-frame comparison with the framewise model | [Step 4](docs/step4.md) |
| Direction B | Three global scale estimators fitted on development data and frozen for testing | [Step B](docs/stepB.md) |
| Direction C | Local transition compression, RGB localization, development-set parameter selection, and ablations | [Step C](docs/stepC.md) |
| Background blur | Application comparison using RAW/refined depth with identical focus settings and renderer | [Application](docs/background_blur.md) |

## Quick Start

Run all commands from the repository root. First obtain the four upstream repositories pinned in `configs/versions.yaml`, following [Step 0](docs/step0.md), then create the environments:

```bash
conda env create -f environment.yml
conda env create -f environment-unidepth.yml
./scripts/prepare_data.sh
./scripts/download_checkpoints.sh
conda run -n aiaa3201 python -m pytest -q -p no:cacheprovider
```

The main environment is `aiaa3201`; UniDepth inference uses `aiaa3201-unidepth`. Datasets, checkpoints, videos, third-party repositories, and run outputs are not distributed with the source code. Prepare them according to the task documentation. The full test suite requires upstream source code. When completed experiment outputs are available, verification commands check their identities, numerical results, and coverage. Runs refuse to overwrite existing outputs; use a new output directory when repeating an experiment.

The designated video is `data/davis_rollercoaster.mp4`. All 70 real frames are processed at 24 FPS. Video predictions are relative depth; their display colors do not represent a shared metric distance scale.

## Evaluation Protocol and Results

NYUv2 uses the official 795 development images and 654 test images. Predictions have resolution 480×640. Evaluation uses crop `[45:471,41:601]`, valid GT depths `0.001 < GT < 10 m`, and equal image weighting. The primary native metric results use `alignment:none`; GT-assisted alignment, oracle alignment, and externally calibrated camera information are diagnostic only.

| Native metric model | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |
|---|---:|---:|---:|
| Depth Pro | 0.10047157 | 0.39221681 | 0.91517394 |
| UniDepthV2-S | 0.11454373 | 0.39884996 | 0.89217973 |

B uses development GT only to fit one global scale per model and estimation rule. C selects parameters on 636 tuning images, then evaluates fixed parameters on 159 validation images and 654 test images. The test split has already been inspected, so methodological findings are exploratory rather than a new independent blind evaluation.

For Depth Pro and UniDepthV2-S respectively, C increases official SI F1 by 0.02313144/0.01661394 and reduces transition width on common measurable profiles by 20.10%/15.22%. These gains come with increased metric errors, texture-induced false edges, and unavailable profiles. See the task documentation and [results summary](docs/current_results.md) for complete results and limitations. Recorded runtimes describe the original experiments and do not predict performance on other devices.

## Repository Structure and Sources

`src/` contains task implementations and shared components; `pipelines/` contains orchestration entry points; `scripts/` provides shell commands; `configs/` stores fixed protocols and versions; `tests/` contains unit and integration checks; `docs/` documents procedures and results; and `reports/` contains report materials. See the [project structure](docs/project_structure.md) for detailed responsibilities.

Read-only analysis for B and C is available through `pipelines/part3_b/analyze.py` and `pipelines/part3_c/analyze.py`, respectively. Shared analysis archival utilities are in `src/common/analysis/`.

Third-party sources are listed in `configs/versions.yaml`. Attribution and licensing for adapted implementations are recorded in `configs/provenance/part3_frozen_sources.json`. Retain applicable licenses; these notices do not grant a blanket license to other code.

Direction C uses `part3_c` throughout the source, configuration, pipeline, and script directories. See [Step C](docs/stepC.md) for reproduction. Existing results retain their original serialized identifiers; registered path mappings preserve access without rewriting predictions or run records.
