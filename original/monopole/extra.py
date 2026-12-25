"""Extra checks: blind prediction test, mesh convergence, radiation patterns."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, os, json, multiprocessing as mp
os.environ['NT'] = '1'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mono
from ml import *
from opt import ens
from gen import LO, HI

F = np.linspace(300, 600, 301)
BAND = (F >= 380) & (F <= 470)
x = [float(v) for v in np.load('runs/f_free.npz')['x']]


def one(a):
    n, xx, c = a
    p = f'{HERE}/runs/{n}.npz'
    if os.path.exists(p):
        return
    o = mono.simulate(list(xx), f'/tmp/mono_{n}', **c)
    np.savez(p, x=xx, **o)


if __name__ == '__main__':
    # blind test: predictions are written to disk before any simulation
    X, G = load('runs/[do]*.npz')
    N = LO + np.random.default_rng(2026).random((20, 6)) * (HI - LO)
    if not os.path.exists('blind_pred.npy'):
        np.save('blind_pred.npy', ens(X, G, N))
    jobs = [(f'b{i:02d}', N[i], {}) for i in range(20)]
    jobs += [('m_res3', np.array(x), dict(res=3.0, nz=3)), ('m_res2', np.array(x), dict(res=2.0, nz=3))]
    with mp.Pool(2) as pool:
        pool.map(one, jobs)
    P = np.load('blind_pred.npy')
    _, Gs = load('runs/b*.npz')
    out = score(Gs, P)
    w = lambda A: A[:, B1].max(1)
    out['pass_agree'] = int(((w(P) <= -10) == (w(db(Gs)) <= -10)).sum())
    out['sim_pass'] = int((w(db(Gs)) <= -10).sum())
    print('BLIND', out)
    s11 = lambda Z: 20 * np.log10(np.abs((Z - 50) / (Z + 50)))
    for n in ['f_free', 'm_res3', 'f_fine_mesh', 'm_res2']:
        s = s11(np.load(f'runs/{n}.npz')['Z'])
        m = F[s <= -10]
        print('MESH', n, round(float(s[BAND].max()), 1), [round(float(s[np.argmin(abs(F - f))]), 1) for f in (406, 433, 460)], m.min(), m.max())
    plt.figure(figsize=(5, 5))
    plt.plot(w(db(Gs)), w(P), 'o')
    lim = [min(w(db(Gs)).min(), w(P).min()) - 1, 0]
    plt.plot(lim, lim, 'k--', lw=1)
    plt.xlabel('Simulated worst S11, 380-470 MHz (dB)')
    plt.ylabel('Predicted before simulating (dB)')
    plt.title('Blind test on 20 new designs')
    plt.tight_layout()
    plt.savefig('blind_test.png', dpi=140)
    # radiation patterns: phi=0 is the x-z plane, phi=90 the y-z plane
    d = np.load('runs/f_free.npz')
    th = np.arange(0, 181, 5.0)
    ph = np.arange(0, 361, 10.0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5), subplot_kw=dict(projection='polar'))
    for a, (p0, t) in zip(ax, [(0, 'x-z plane (across the board)'), (90, 'y-z plane (along the board)')]):
        i, j = np.argmin(abs(ph - p0)), np.argmin(abs(ph - (p0 + 180)))
        for f in (406, 433, 460):
            E = d[f'E{f}']
            v = np.r_[E[:, i], E[::-1, j]]
            ang = np.radians(np.r_[th, 360 - th[::-1]])
            a.plot(ang, np.clip(20 * np.log10(v / E.max() + 1e-6), -30, 0), label=f'{f} MHz')
        a.set_theta_zero_location('N')
        a.set_theta_direction(-1)
        a.set_ylim(-30, 0)
        a.set_title(t)
    ax[0].legend(loc='lower left', fontsize=8)
    plt.tight_layout()
    plt.savefig('patterns.png', dpi=140)
    print('DONE')
