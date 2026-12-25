"""Predict S11 for a new monopole, without a solver.
usage (from this folder): python predict.py Lr Wr margin Lg gap cut      (mm; cut is 0 to 0.7)
"""
import sys
from ml import *

names = ['Lr', 'Wr', 'margin', 'Lg', 'gap', 'cut']
lo, hi = [90, 30, 3, 60, 1, 0.0], [200, 150, 40, 170, 20, 0.7]
if len(sys.argv) != 7:
    sys.exit(__doc__)
x = np.array([[float(v) for v in sys.argv[1:]]])
for n, v, a, b in zip(names, x[0], lo, hi):
    if not a <= v <= b:
        print(f'warning: {n}={v} is outside the training range {a}-{b}; do not trust the result')
X, G = load('runs/[do]*.npz')
p = (fit_predict('Neural network', 'dB', False, X, G, x)
     + fit_predict('Gaussian process', 'dB', False, X, G, x)
     + fit_predict('Neural network', 'gamma', True, X, G, x))[0] / 3
for f in (406, 433, 460):
    print(f'{f} MHz: S11 {p[np.argmin(abs(FS - f))]:.1f} dB')
print(f'worst S11, 380-470 MHz: {p[B1].max():.1f} dB')
