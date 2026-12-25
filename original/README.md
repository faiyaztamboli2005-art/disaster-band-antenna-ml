# Machine-learning design of a printed monopole for disaster-response bands

Faiyaz Rafik Tamboli, SVERI's College of Engineering, Pandharpur.
Supervisor: Prof. Snehal Abhangrao. Proposed under the IEEE AP-S USRS 2026.

**All new results here are simulations (openEMS). Nothing has been fabricated or measured.**

## Results
- Monopole matched (S11 <= -10 dB) from at least 355 to 525 MHz across four meshes; finer meshes still shift values.
- About 93 % simulated efficiency, 2.1 dBi realized gain.
- Model error: 0.92 dB (neural network) on 64 held-out designs; 0.59 dB (three-model average) on 20 new designs.
- Fails near wet soil and metal; a body absorbs most of the power.

![design](figures/monopole_design.png)

## How the ML model works
Input: six antenna dimensions. Output: S11 from 300 to 600 MHz.
Trained on 243 space-filling simulations, then 24 model-proposed ones.
The final predictor averages two neural-network setups and a Gaussian process.

## Try it (no solver needed)
    pip install -r requirements.txt
    cd monopole
    python predict.py 105.4 106.8 25.7 165.9 5.9 0.60
    python compare.py      # repeats the model comparison (overwrites compare.json)

The example above is the chosen design, which is close to the training data, so it is a demonstration, not a test.
Small differences between library versions are expected.

## Folders
- `monopole/`    Stage 2: simulation, training, design search, verification, data
- `patch_study/` rebuilt 433 MHz patch in environments (not the Stage 1 geometry)
- `stage1/`      pooled results of the original 433 MHz work (MATLAB and Ansys were used in Stage 1)
- `figures/`     plots

Re-running simulations needs openEMS with its Python interface (developed on Linux).

## Use of AI assistance
An AI assistant, Claude (Anthropic), was used in December 2026. It analysed the Stage 1 data,
wrote and ran the openEMS and machine learning code, and drafted this README.
