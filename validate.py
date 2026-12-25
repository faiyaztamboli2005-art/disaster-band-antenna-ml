"""Run from repository root. No solver required."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut, cross_val_predict
root=Path('original/monopole')
sys.path.insert(0,str(root))
import ml
out=Path('results')
def save(name,d):
    pd.DataFrame(d).to_csv(out/(name+'.csv'),index=False)
d=pd.read_csv('original/stage1/pooled_runs.csv')
assert ((abs(d.fr-433)<=2)&(d.s11<=-10)).equals(d.pass_)
print('passes',d.pass_.sum(),'missing R',d.R.isna().sum(),'reported reduction %',100*(1-1.71/3.58))
s=d[d.src=='sweep64']
x=s.iloc[:,:8].values
y=s.fr.values
# First-order electrical length proxy, calibration on training rows only
q=1/(x[:,1]*np.sqrt(x[:,0]))
p=cross_val_predict(make_pipeline(StandardScaler(),Ridge(alpha=1)),x,y,cv=LeaveOneOut())
h=q*(np.dot(q,y)-q*y)/(q@q-q*q)
save('loo',dict(cid=s.cid,actual=y,ridge=p,scaled=h))
mid=(y>420)&(y<446)
for a in [p,h]:
    print('LOO full, interior, edge count',abs(y-a).mean(),abs(y-a)[mid].mean(),sum(~mid))
patch=pd.read_csv('original/patch_study/all_runs.csv').iloc[1:12]
print('patch S only / joint',sum(patch.s11_433<=-10),sum((patch.s11_433<=-10)&(abs(patch.fr_MHz-433)<=2)))
f=np.arange(300,601)
band=(f>=380)&(f<=470)
def read(n):
    return np.load(root/'runs'/(n+'.npz'))
def curve(n):
    z=read(n)['Z']
    assert z.shape==(301,) and np.isfinite(z).all()
    return 20*np.log10(abs((z-50)/(z+50)))
def intervals(a):
    k=np.where(a<=-10)[0]
    return ' | '.join(f'{f[g[0]]}-{f[g[-1]]}' for g in np.split(k,np.where(np.diff(k)>1)[0]+1) if len(g))
runs=sorted(t.stem for t in (root/'runs').glob('*.npz'))
rows=[]
for n in runs:
    a=curve(n)
    l,w,m,g,t,c=read(n)['x']
    row=dict(run=n,area_mm2=(w+2*m)*(l+g+t+5),worst_dB=max(a[band]),matched_MHz=intervals(a),coverage_pct=100*np.mean(a[band]<=-10))
    for j in [406,433,460]:
        row[f's{j}']=a[j-300]
        if f'eff{j}' in read(n):
            e=float(read(n)[f'eff{j}'])
            row[f'rad{j}']=100*e
            row[f'total{j}']=100*e*(1-10**(a[j-300]/10))
            row[f'dBi{j}']=float(read(n)[f'realized{j}'])
    rows.append(row)
save('metrics',rows)
r=pd.DataFrame(rows).set_index('run')
pool=r.loc[r.index.str.startswith(('d','o'))]
sel=pool[pool.worst_dB<=pool.worst_dB.min()+4].area_mm2.idxmin()
assert np.array_equal(read(sel)['x'],read('f_free')['x'])
print('selection',sel,pool.loc[pool.worst_dB.idxmin()].iloc[:2],pool.loc[sel].iloc[:2])
print(r.loc[r.index.str.startswith(('f','m')),['worst_dB','matched_MHz','coverage_pct','s433','rad433','total433']].round(3))
for i,o in enumerate(json.load(open(root/'opt.json')),1):
    v=r.loc[r.index.str.startswith(f'o{i}')].worst_dB.values
    v=np.array([curve(n)[band][::5].max() for n in r.index if n.startswith(f'o{i}')]); assert np.allclose(o['sim'],v)
    print('round, best, proposal MAE',i,min(v),np.mean(abs(o['pred']-v)))
print('initial',pool.iloc[:243].worst_dB.min())
X,G=ml.load(str(root/'runs/[do]*.npz'))
B,T=ml.load(str(root/'runs/b*.npz'))
lo=np.array([90,30,3,60,1,0])
span=np.array([110,120,37,110,19,.7])
assert np.allclose(B,lo+np.random.default_rng(2026).random((20,6))*span)
print('LHS agrees',np.allclose(X[:243],lo+qmc.LatinHypercube(6,seed=1).random(320)[:243]*span))
assert len(np.unique(np.vstack([X,B]),axis=0))==287
P=np.load(root/'blind_pred.npy')
Y=ml.db(T)
w=lambda a:a[:,ml.B1].max(1)
err=abs(Y-P).mean(1)
save('blind',dict(id=[f'b{i:02}' for i in range(20)],mae=err,actual=w(Y),prediction=w(P)))
print(ml.score(T,P),w(Y).min(),w(P).min(),np.quantile(np.random.default_rng(42).choice(err,(10000,20)).mean(1),[.025,.975]),err.max())
assert np.isclose(err.mean(),.59,atol=.005)
if '--fit' in sys.argv:
    E=np.mean([ml.fit_predict(n,t,b,X,G,B) for n,t,b in [('Neural network','dB',False),('Gaussian process','dB',False),('Neural network','gamma',True)]],0)
    print('refit',ml.score(T,E),'max prediction delta',abs(E-P).max())
    np.save(out/'refit_blind.npy',E)
    tr,te=ml.train_test_split(np.arange(243),test_size=64,random_state=42)
    rows=[]
    for t in ['dB','gamma']:
        for b in (False,True):
            pred=ml.fit_predict('Neural network',t,b,X[tr],G[tr],X[te])
            rows.append(dict(target=t,derived=b,**ml.score(G[te],pred)))
    save('ablation',rows)
    print(rows)
