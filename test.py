"""Check processed outputs against the research record."""
import numpy as np
import pandas as pd
import json
from pathlib import Path

r=pd.read_csv('results/metrics.csv').set_index('run')
assert len(r)==301
m=r.loc[['f_free','m_res3','f_fine_mesh','m_res2']]
assert m.matched_MHz.tolist()==['348-525','351-546','352-556','355-572']
assert r.loc['f_wet_soil_10mm','matched_MHz']=='328-341 | 478-533'
e=r[r.index.str.endswith('mm')]
assert (e.coverage_pct==100).sum()==3
assert ((e.coverage_pct==100)&(e.total433>=50)).sum()==1
assert np.isclose(r.loc['f_muscle_10mm','total433'],5.798,atol=.001)
a=pd.read_csv('results/ablation.csv')
assert np.allclose(a.band_worst_MAE,[.751,.664,.758,.698],atol=.0006)
b=pd.read_csv('results/blind.csv')
assert b.actual.min()>-10 and len(b)==20
assert abs(b.mae.mean()-.590114)<1e-5
assert np.max(abs(np.load('original/monopole/blind_pred.npy')-np.load('results/refit_blind.npy')))<1e-5
t=pd.read_csv('results/loo.csv')
assert len(t)==64 and np.isclose(abs(t.ridge-t.actual).mean(),2.68506)
u,v=[json.load(open(p)) for p in ('original/monopole/compare.json','results/refit.json')]
assert len(u)==len(v)==14
for i,j in zip(u,v):
    assert (i['model'],i['target'])==(j['model'],j['target'])
    assert abs(i['test']['curve_MAE']-j['test']['curve_MAE'])<.01
assert len(list(Path('figures').glob('*.pdf')))==8
print('PASS: regression checks')
