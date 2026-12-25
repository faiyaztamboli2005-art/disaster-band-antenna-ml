"""Stage 1 reanalysis (December 2026, written with AI assistance).
Leave-one-design-out over the 64 sweep64 designs: a circuit-parameter surrogate
against a direct Gaussian process for each frequency. Reads sweep64_curves.csv."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings('ignore')
G = ['epsilon_r', 'patchLength_mm', 'patchWidth_mm', 'feedX_mm', 'feedY_mm',
     'feedDiameter_mm', 'substrateThickness_mm', 'notchFraction']

def s11_of(f, f0, r0, q, xs):
    """Parallel RLC resonator in series with a reactance, 50 ohm reference."""
    z = r0 / (1 + 1j * q * (f / f0 - f0 / f)) + 1j * xs
    return 20 * np.log10(np.abs((z - 50) / (z + 50)))

def gp():
    return make_pipeline(StandardScaler(), GPR(C(1) * Matern([3] * 8, (0.1, 100), nu=2.5)
                         + WhiteKernel(0.1, (1e-3, 3)), normalize_y=True, random_state=0))

data = pd.read_csv(Path(__file__).with_name('sweep64_curves.csv'))
params, curves, inputs = [], [], []
for _, d in data.groupby('caseID', sort=False):
    d = d.sort_values('frequency_MHz')
    f = d.frequency_MHz.values
    z = d.R_Ohm.values + 1j * d.X_Ohm.values

    def residual(p):
        e = p[1] / (1 + 1j * p[2] * (f / p[0] - p[0] / f)) + 1j * p[3] - z
        return np.r_[e.real, e.imag]

    start = f[np.argmax(d.R_Ohm.values)]
    fit = min((least_squares(residual, [start, d.R_Ohm.max(), q, 0],
                             bounds=([380, 1, 3, -100], [500, 300, 500, 100]))
               for q in (40, 80, 150)), key=lambda s: s.cost)
    params.append(fit.x)
    curves.append(d.S11_dB.values)
    inputs.append(d[G].iloc[0].values)
P, S, X = np.array(params), np.array(curves), np.array(inputs, float)
assert len(S) == 64

pred = {'direct GP': np.zeros_like(S), 'circuit GP': np.zeros_like(S)}
for i in range(64):
    tr = np.arange(64) != i
    pred['direct GP'][i] = gp().fit(X[tr], S[tr]).predict(X[i:i + 1])[0]
    q = [gp().fit(X[tr], P[tr, j]).predict(X[i:i + 1])[0] for j in range(4)]
    pred['circuit GP'][i] = s11_of(f, *q)

k = np.argmin(np.abs(f - 433))
err = {}
for name, o in pred.items():
    err[name] = (np.abs(f[o.argmin(1)] - f[S.argmin(1)]).mean(),
                 np.abs(o - S).mean(), np.abs(o[:, k] - S[:, k]).mean())
    print('%-10s resonance MAE %.3f MHz | curve MAE %.3f dB | S11@433 MAE %.3f dB'
          % ((name,) + err[name]))
assert abs(err['direct GP'][0] - 3.58) < 0.05 and abs(err['circuit GP'][0] - 1.71) < 0.05
print('PASS: resonance errors 3.58 and 1.71 MHz reproduced')
