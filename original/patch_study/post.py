import json,numpy as np,csv,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
L=lambda n:json.load(open(f'runs/{n}.json'))
F=L('free');P=np.load('runs/free_ff.npz')
def rho(n):
    q=np.load(f'runs/{n}_ff.npz');w=np.sin(np.radians(P['th']))[:,None]*np.ones_like(P['E']); 
    a,b=P['E']/P['E'].max(),q['E']/q['E'].max()
    m=lambda x:(w*x).sum()/w.sum(); da,db=a-m(a),b-m(b)
    return m(da*db)/np.sqrt(m(da*da)*m(db*db))
g=lambda d:10**(d/20)
names={'free':'Free space'}
for k,v in [('wet_soil','Wet soil'),('muscle','Muscle tissue'),('concrete','Concrete')]:
    names.update({k+'_front10':v+', front 10 mm',k+'_front30':v+', front 30 mm',k+'_back10':v+', behind 10 mm'})
names.update(metal_back10='Metal plate, behind 10 mm',metal_front30='Metal plate, front 30 mm')
rows=[]
for n,l in names.items():
    d=L(n);r=rho(n);df=d['fr_MHz']-F['fr_MHz'];dG=d['realized_dBi']-F['realized_dBi']
    t=[df/2,(g(d['s11_433'])-g(F['s11_433']))/0.316,dG/3,(1-r)/0.1]
    rows.append(dict(case=l,fr_MHz=round(d['fr_MHz'],1),shift_MHz=round(df,1),S11_433_dB=round(d['s11_433'],1),efficiency_pct=round(100*d['eff'],1),
      gain_dBi=round(d['gain_dBi'],1),realized_gain_dBi=round(d['realized_dBi'],1),pattern_corr=round(float(r),3),R=round(float(np.sqrt(np.mean(np.square(t)))),2),
      passes=bool(d['s11_433']<=-10 and abs(d['fr_MHz']-433)<=2)))
w=csv.DictWriter(open('environment_results.csv','w'),rows[0].keys());w.writeheader();w.writerows(rows)
allr=[L(n) for n in list(names)+['free_fineair','free_finemesh','er_low','er_high','gnd20','gnd80','tand_low']]
w=csv.DictWriter(open('all_runs.csv','w'),allr[0].keys(),extrasaction='ignore');w.writeheader();w.writerows(allr)
for r in rows: print(r)
fig,ax=plt.subplots(3,1,figsize=(8,11),sharex=True)
for a,side,title in zip(ax,['front10','front30','back'],['Material 10 mm in front','Material 30 mm in front','Material 10 mm behind']):
    sel=['free']+([f'{m}_{side}' for m in ['wet_soil','muscle','concrete']] if side!='back' else ['wet_soil_back10','muscle_back10','concrete_back10','metal_back10'])
    if side=='front30': sel+=['metal_front30']
    for n in sel:
        d=np.load(f'runs/{n}.npz');a.plot(d['f']/1e6,d['s11'],label=names[n],lw=2.2 if n=='free' else 1.3,color='k' if n=='free' else None)
    a.axhline(-10,ls='--',c='grey',lw=.8);a.axvline(433,ls=':',c='grey');a.set_xlim(405,460);a.set_ylim(-40,0);a.set_ylabel('S11 (dB)');a.set_title(title);a.legend(fontsize=8)
ax[-1].set_xlabel('Frequency (MHz)');plt.tight_layout();plt.savefig('environment_S11.png',dpi=150)
