# Printed monopole research archive • IEEE AP-S USRS 2026

Faiyaz Rafik Tamboli, SVERI’s College of Engineering, Pandharpur. Supervisor Prof. Snehal Abhangrao.

This package reproduces the analysis of simulated antennas. No hardware measurements are included. Start with the commands below. The historical README, plots, comments and summaries under original/ describe the earlier work and are retained for provenance. Use results/metrics.csv for corrected contiguous intervals.

## Quick start on Linux

Use Python 3.12 (tested interpreter 3.12.16), from this directory. The supplied outputs permit review without any solver. Check the original distribution before regenerating outputs.

    sha256sum -c SHA256SUMS
    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -B validate.py --fit
    python figures.py
    python test.py

The five directly used packages are pinned to the versions tested. Transitive packages, operating system and linear algebra libraries are not frozen. Training method and scores can vary with these. No network is needed after installation. Do not run Python with optimization flags that disable assertions.

## Execution and data map

- original/ retains all 329 input files from disaster-band-antenna-ml.zip with the top folder renamed. Input ZIP SHA-256 was f7f8c223bcce2965d84251b8f48b5e101825c3554a08ea00fe690e2730a30b4c. Avoid running scripts there in place because some overwrite records or reuse cached results.
- original/stage1/pooled_runs.csv contains 139 runs. The first eight columns describe material and geometry. Use src and cid together. fr is in MHz, s11 in dB at 433 MHz, R and X in ohms. Forty missing R values are not imputed. The sweep64 subset produces results/loo.csv using geometry alone. The 3.58 and 1.71 MHz resonance errors (direct and circuit-parameter Gaussian processes) are reproduced by `python -B stage1/circuit_surrogate.py`, which reads the 64 impedance sweeps in stage1/sweep64_curves.csv. The circuit model does not improve S11 at 433 MHz (2.65 against 2.12 dB).
- original/patch_study/all_runs.csv contains 19 rows including the reference and 11 loads. environment_results.csv contains the historical composite score. Its original field grids are missing. The pass flag includes a 2 MHz resonance tolerance.
- original/monopole/runs contains NPZ files with x = radiator length, width, margin, ground length, gap (all mm), cut fraction. Z contains 301 complex ohm samples from 300 to 600 MHz. Optional eff, realized and E keys carry radiation efficiency as a fraction, realized gain in dBi and field magnitude by frequency. d000–d242 are the seed-1 initial subset, o1 and o2 the 24 optimization trials, b00–b19 the seed-2026 blind set, f and m the final and mesh checks. The extra test.npz is included in metrics.csv only and excluded from all study groups.
- validate.py reads every sweep, recomputes S11 and the 4 dB area selection, checks opt.json at 5 MHz, and produces metrics.csv (1 MHz, no clipping), blind.csv and loo.csv. Empty interval fields mean no matched sample. Missing efficiency means no saved far field. rad and total columns are percentages. Adjacent intervals are listed separately. The 433 MHz screen is exploratory.
- The --fit option also refits the original three predictors using ml.py and generates refit_blind.npy and ablation.csv. The ensemble uses the original direct network without added features. The new feature comparison was performed after inspecting the original holdout. No environmental data enter training. results/checks.txt records the validation run.
- Run python compare_refit.py to repeat all 13 fitted configurations plus a mean comparator in a disposable directory. It replaces results/refit.json. The archived compare.json remains intact. results/benchmark.log records the tested run. Re-run python figures.py and python test.py afterwards. Figures 1–8 are workflow, resonance, layout, models, blind, mesh, loads and power. All are vector PDFs.
- The blind score uses clipped reference curves on a 5 MHz grid. Compute R² by summing residual squares across designs and frequencies and dividing by total variation around the per-frequency means, then subtracting from one. The uncertainty interval resamples 20 designs with replacement 10,000 times, seed 42. It excludes training and solver uncertainty. The blind set contains zero positives.
- The historical predict.py uses nearest bins for labels 406 and 433 (actually 405 and 435 MHz). For exact nominal values use the 1 MHz results table. Historical final.py has a 2 dB comment, but executes a 4 dB threshold. Its endpoint method can straddle gaps.

## Optional electromagnetic runs

These routes require separate Linux installations of openEMS and CSXCAD with Python bindings. See https://docs.openems.de/en/stable/intro.html. Test imports first. The archived runs were made with openEMS 0.37.0.post1.dev102+g37022fcd1 (openEMS-Project commit 71dec6f). Solver execution was unavailable in this revision. The wrappers create new replay directories, refuse an existing directory, and leave original/ untouched. Use a fresh extraction for repeat runs.

    python -c "import openEMS, CSXCAD"
    python replay.py selected
    python replay.py search
    python replay.py patch

Choose each route independently. The selected route uses o1_02 to generate 13 verification runs in replay_selected/runs. Compare Z against the corresponding files in original/monopole/runs. Search seeds a fresh workspace with only d files, runs opt.py rounds 1 and 2, final.py and extra.py. It can be expensive. Do not run gen.py to reconstruct the archived split because it requests 320 designs. The last 77 are absent for unknown reasons. The patch route requires bash and GNU timeout. It renames queue.py to avoid masking the standard library and runs post.py after simulation. Inspect each solver log and completion condition before using generated data.

The authoritative input definitions are mono.py, final.py, extra.py, patch_study/model.py and patch_study/queue.py. Monopole defaults use PEC, 1.5 mm FR-4, 50 ohms, PML_8 on six faces, 260 mm outer padding, 4 mm local spacing and two cells through the substrate. Refinements use 3, 2.5 and 2 mm with three substrate cells. The outer grid limit changes from 30 to 12 mm under loading. The patch uses different 400 × 300 mm blocks, a 0.1 MHz sweep and 300 mm padding. Neither includes a connector. No solver replay can recover the missing Stage 1 solver project.

## Provenance

Claude (Anthropic) analysed the Stage 1 data, including the circuit-parameter surrogate, implemented and ran the openEMS and machine-learning work, and drafted text in December 2026. OpenAI ChatGPT assisted with the revision, independent reanalysis, testing, documentation and vector artwork. The original proposal and application contain personal information and are excluded from this archive.
