"""Verify the best design: finer mesh, tolerances, environments, figures."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, os, json, glob, csv, multiprocessing as mp
os.environ['NT'] = '1'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mono
from ml import *

F = np.linspace(300, 600, 301)
BAND = (F >= 380) & (F <= 470)
paths = sorted(glob.glob('runs/[do]*.npz'))


def s11(Z):
    return 20 * np.log10(np.abs((Z - 50) / (Z + 50)))


worst = [s11(np.load(p)['Z'])[BAND].max() for p in paths]
# among designs within 2 dB of the best, take the smallest board
area = []
for p in paths:
    Lr, Wr, m, Lg, gap, cut = np.load(p)['x']
    area.append((Wr + 2 * m) * (Lg + gap + Lr + 5))
ok = [i for i in range(len(paths)) if worst[i] <= min(worst) + 4]
best = min(ok, key=lambda i: area[i])
x = [float(v) for v in np.load(paths[best])['x']]

CASES = {'free': dict(ff=True), 'fine_mesh': dict(res=2.5, nz=3, ff=True),
         'er_4.2': dict(er=4.2), 'er_4.6': dict(er=4.6)}
for m in ['wet_soil', 'muscle', 'concrete']:
    for g in [10, 30]:
        CASES[f'{m}_{g}mm'] = dict(env=m, gap_env=g, ff=True)
CASES['metal_30mm'] = dict(env='metal', gap_env=30, ff=True)


def one(a):
    n, c = a
    o = mono.simulate(x, f'/tmp/mono_f_{n}', **c)
    np.savez(f'{HERE}/runs/f_{n}.npz', x=x, **o)


if __name__ == '__main__':
    todo = [(n, c) for n, c in CASES.items() if not os.path.exists(f'runs/f_{n}.npz')]
    with mp.Pool(2) as pool:
        for _ in pool.imap_unordered(one, todo):
            pass
    rows = []
    for n in CASES:
        d = np.load(f'runs/f_{n}.npz')
        s = s11(d['Z'])
        r = dict(case=n, worst_S11_380_470=round(float(s[BAND].max()), 1))
        for f0 in (406, 433, 460):
            r[f'S11_{f0}'] = round(float(s[np.argmin(abs(F - f0))]), 1)
            if f'eff{f0}' in d:
                r[f'eff{f0}_pct'] = round(100 * float(d[f'eff{f0}']), 1)
                r[f'realized{f0}_dBi'] = round(float(d[f'realized{f0}']), 1)
        low = F[s <= -10]
        r['matched_from_MHz'] = float(low.min()) if len(low) else None
        r['matched_to_MHz'] = float(low.max()) if len(low) else None
        rows.append(r)
        print(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(open('monopole_results.csv', 'w'), keys)
    w.writeheader()
    w.writerows(rows)
    Lr, Wr, m, Lg, gap, cut = x
    Wg = Wr + 2 * m
    y0 = Lg + gap
    print('DESIGN', dict(Lr=Lr, Wr=Wr, margin=m, Wg=Wg, Lg=Lg, gap=gap, cut=cut,
                         cut_w=cut * Wr / 2, cut_h=0.2 * Lr, board_L=y0 + Lr + 5))

    fig, ax = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw=dict(width_ratios=[1, 2, 2]))
    a = ax[0]
    a.add_patch(Rectangle((-Wg / 2, 0), Wg, y0 + Lr + 5, fc='#dce8d4', ec='k'))
    a.add_patch(Rectangle((-Wg / 2, 0), Wg, Lg, fc='#999999', alpha=.6))
    cw, ch = cut * Wr / 2, 0.2 * Lr
    for xy, wd, ht in [((-1.45, 0), 2.9, y0), ((-Wr / 2, y0 + ch), Wr, Lr - ch), ((-Wr / 2 + cw, y0), Wr - 2 * cw, ch)]:
        a.add_patch(Rectangle(xy, wd, ht, fc='#c87533'))
    a.set_xlim(-Wg / 2 - 10, Wg / 2 + 10)
    a.set_ylim(-10, y0 + Lr + 15)
    a.set_aspect('equal')
    a.set_title('Layout, mm (grey: back ground)')
    for n, l in [('free', 'Free space'), ('fine_mesh', 'Finer mesh'), ('er_4.2', 'er 4.2'), ('er_4.6', 'er 4.6')]:
        ax[1].plot(F, s11(np.load(f'runs/f_{n}.npz')['Z']), label=l)
    for n in ['free'] + [k for k in CASES if k.endswith('mm')]:
        ax[2].plot(F, s11(np.load(f'runs/f_{n}.npz')['Z']), label=n.replace('_', ' '),
                   lw=2.5 if n == 'free' else 1, color='k' if n == 'free' else None)
    for a, t in zip(ax[1:], ['Mesh and substrate checks', 'Environments']):
        a.axvspan(380, 470, color='g', alpha=.08)
        a.axhline(-10, ls='--', c='grey')
        a.set_ylim(-35, 0)
        a.set_xlabel('MHz')
        a.set_ylabel('S11 (dB)')
        a.set_title(t)
        a.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig('monopole_design.png', dpi=140)

    res = json.load(open('compare.json'))
    names = [f"{r['model']}{' (complex)' if r['target'] == 'gamma' else ''}" for r in res]
    plt.figure(figsize=(8, 5))
    plt.barh(names, [r['test']['curve_MAE'] for r in res])
    plt.gca().invert_yaxis()
    plt.xlabel('Mean S11 curve error on 64 unseen designs, dB')
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=140)
    print('DONE')
