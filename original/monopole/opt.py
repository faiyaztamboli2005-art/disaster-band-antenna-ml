"""One round of surrogate-guided design. usage: python opt.py ROUND"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, sys, os, multiprocessing as mp, json
os.environ['NT'] = '1'
import mono
from ml import *
from gen import LO, HI


def ens(X, G, C):
    a = fit_predict('Neural network', 'dB', False, X, G, C)
    b = fit_predict('Gaussian process', 'dB', False, X, G, C)
    c = fit_predict('Neural network', 'gamma', True, X, G, C)
    return (a + b + c) / 3


def one(a):
    n, x = a
    o = mono.simulate(list(x), f'/tmp/mono_{n}')
    np.savez(f'{HERE}/runs/{n}.npz', x=x, **o)


if __name__ == '__main__':
    rnd = int(sys.argv[1])
    log = json.load(open('opt.json')) if os.path.exists('opt.json') else []
    X, G = load('runs/[do]*.npz')
    w = db(G)[:, B1].max(1)
    print('round', rnd, 'n', len(X), 'best worst-S11 so far', round(w.min(), 2), flush=True)
    rng = np.random.default_rng(rnd)
    top = X[np.argsort(w)[:25]]
    near = top[rng.integers(0, len(top), 20000)] + rng.normal(0, .05, (20000, 6)) * (HI - LO)
    C = np.r_[LO + rng.random((20000, 6)) * (HI - LO), np.clip(near, LO, HI)]
    P = ens(X, G, C)
    v = P[:, B1].max(1)
    sel = []
    for i in np.argsort(v):
        if all(np.linalg.norm((C[i] - C[j]) / (HI - LO)) > 0.12 for j in sel):
            sel.append(i)
        if len(sel) == 12:
            break
    with mp.Pool(2) as pool:
        pool.map(one, [(f'o{rnd}_{k:02d}', C[i]) for k, i in enumerate(sel)])
    _, Gs = load(f'runs/o{rnd}_*.npz')
    r = db(Gs)[:, B1].max(1)
    log.append(dict(round=rnd, pred=v[sel].tolist(), sim=r.tolist()))
    json.dump(log, open('opt.json', 'w'))
    print(' predicted', np.round(v[sel], 1).tolist(), '\n simulated', np.round(r, 1).tolist())
    print('DONE')
