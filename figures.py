"""Regenerate vector artwork from processed tables and archived solver records."""
import numpy as np,pandas as pd,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
C=['#143959','#007D79','#BB5223','#79559B','#477AAB']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8497a6','axes.labelcolor':C[0],'text.color':C[0],'pdf.fonttype':42,'axes.prop_cycle':plt.cycler(color=C)})
def save(n):
    plt.savefig('figures/'+n+'.pdf',bbox_inches='tight',pad_inches=.07)
    plt.close()
def pair(h=3):
    return plt.subplots(1,2,figsize=(8,h),layout='constrained')[1]
def data(n):
    return np.load('original/monopole/runs/'+n+'.npz')
fig,a=plt.subplots(figsize=(8,5))
a.set(xlim=(0,8),ylim=(0,5));a.axis('off')
def box(x,y,w,title,sub,k=0):
    a.add_patch(Rectangle((x,y),w,.72,fc=C[k]+'0E',ec=C[k],lw=1))
    a.text(x+w/2,y+.46,title,weight='bold',ha='center',fontsize=10)
    a.text(x+w/2,y+.16,sub,ha='center',fontsize=9)
def arrow(x,y,X,Y):
    a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='->',color=C[0],lw=1.25))
box(.1,4.2,3.65,'433 MHz patch study','139 records • 64 leave-one-out folds')
box(4.25,4.2,3.65,'Separate plain patch','11 loads • substrate sensitivity')
for x in [1.92,6.08]:arrow(x,4.2,x,3.88)
box(.1,3.15,7.8,'Wideband monopole  /  380–470 MHz','Six dimensions → Latin hypercube → 243 archived openEMS impedance sweeps',1)
arrow(1.92,3.15,1.92,2.83)
box(.1,2.1,3.65,'Model comparison','179 development • 64 holdout',1)
arrow(3.75,2.46,4.25,2.46)
box(4.25,2.1,3.65,'Two search rounds','40,000 screened → 12 solved per round',1)
arrow(6.08,2.1,6.08,1.78)
box(.1,1.05,3.65,'Refit ensemble on 267','20 new designs • compare curves')
box(4.25,1.05,3.65,'Select by match and area','4 meshes • 2 εᵣ shifts • 7 loads')
a.plot([4.55,4.55,2,2],[2.1,1.94,1.94,1.90],color=C[0],lw=1)
arrow(2,1.94,2,1.76)
arrow(6.08,1.05,6.08,.73)
box(.1,0,7.8,'Proposed experimental test','Measure baseline → separate mismatch from loss → compare backed prototype',2)
save('workflow')
l,w,m,g,t,c=data('f_free')['x'];W=w+2*m;H=g+t+l+5
fig,axs=plt.subplots(1,3,figsize=(8,3.7),layout='constrained')
for i,a in enumerate(axs[:2]):
    a.set(aspect='equal',xlim=(-90,90),ylim=(-5,290),xlabel='x (mm)',title=['Front • radiator','Rear • ground'][i])
    if not i:a.set_ylabel('y (mm)')
    a.add_patch(Rectangle((-W/2,0),W,H,fc='#edf4f3',ec=C[0]))
    for x,y,b,h in ([(-1.45,0,2.9,g+t),(-w/2,g+t+.2*l,w,.8*l),(-(1-c)*w/2,g+t,(1-c)*w,.2*l)] if not i else [(-W/2,0,W,g)]):
        a.add_patch(Rectangle((x,y),b,h,fc=C[2] if not i else C[1]))
    a.plot(0,0,'o',color=C[0],ms=4)
a=axs[-1];a.set(title='Feed detail',xlabel='x (mm)',xlim=(-27,27),ylim=(155,186),ylabel='y (mm)')
a.add_patch(Rectangle((-27,155),54,g-155,fc=C[1],alpha=.25))
a.add_patch(Rectangle((-1.45,155),2.9,g+t-155,fc=C[2]))
a.add_patch(Rectangle((-(1-c)*w/2,g+t),(1-c)*w,20,fc=C[2]))
a.annotate('',(12,g),(12,g+t),arrowprops=dict(arrowstyle='<->'));a.text(-25,g+2,'5.89 mm',fontsize=9)
a.text(0,179,'Radiator',color='white',ha='center');a.text(4,159,'Back\nground',fontsize=9)
save('layout')
for name,panels in [('mesh',[('Mesh spacing',['free','3','fine_mesh','2'],['4 mm','3 mm','2.5 mm','2 mm']),('Substrate permittivity',['free','er_4.2','er_4.6'],['4.4','4.2','4.6'])]),('loads',[(str(i)+' mm separation',['free','concrete_'+str(i)+'mm','muscle_'+str(i)+'mm','wet_soil_'+str(i)+'mm']+(['metal_30mm'] if i==30 else []),['Air','Concrete','Muscle','Soil','Metal']) for i in [10,30]])]:
    for a,(title,names,labels) in zip(pair(3.45),panels):
        a.axvspan(380,470,color=C[1],alpha=.07)
        a.axhline(-10,color='gray',ls=':',lw=1.1)
        for n,lab,ls in zip(names,labels,['-','--','-.',':','-']):
            z=data('m_res'+n if n.isdigit() else 'f_'+n)['Z']
            a.plot(np.arange(300,601),20*np.log10(abs((z-50)/(z+50))),ls,label=lab,lw=1.6)
        a.set(title=title,xlabel='Frequency (MHz)',ylabel='S₁₁ (dB)',xlim=(300,600),ylim=(-40,1))
        a.legend(loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,ncol=3,fontsize=8.6)
    save(name)
a,b=pair(3.25)
d=pd.read_csv('results/blind.csv')
a.plot([-10,0],[-10,0],'--',c='gray');a.scatter(d.actual,d.prediction,c=C[1])
a.set(xlabel='Simulated worst S₁₁ (dB)',ylabel='Predicted worst S₁₁ (dB)',title='In-band extrema')
b.bar(np.arange(20),d.mae,color=C[0]);b.axhline(d.mae.mean(),color=C[2],ls='--')
b.set(xlabel='Blind design index',xticks=[0,5,10,15,19],ylabel='Mean absolute error (dB)',title='Full-curve errors')
save('blind')
a,b=pair(3.6)
rows=json.load(open('results/refit.json'))
rs=sorted([r for r in rows if r['target']=='dB'],key=lambda r:r['test']['curve_MAE'])
a.barh([r['model'].replace('k-nearest neighbours','k-NN') for r in rs],[r['test']['curve_MAE'] for r in rs],color=C[0]);a.invert_yaxis()
a.set(title='Direct dB models',xlabel='Curve MAE (dB)')
e=pd.read_csv('results/ablation.csv')
for j,k in enumerate(['curve_MAE','band_worst_MAE']):
    b.bar(np.arange(4)+.18*(j-.5)*2,e[k],width=.35,label=['Curve','Band maximum'][j])
b.set(xticks=range(4),xticklabels=['dB','dB +','Γ','Γ +'],ylabel='MAE (dB)',title='Neural network',ylim=(0,1.38));b.legend(frameon=False,fontsize=8,ncol=2)
save('models')
a,b=pair(3.2)
r=pd.read_csv('results/metrics.csv').set_index('run')
r=r.loc[['f_free']+[i for i in r.index if i.endswith('mm')]]
y=np.arange(8)
a.barh(y,r.worst_dB,color=[C[1] if v<=-10 else C[2] for v in r.worst_dB]);a.axvline(-10,ls='--',color=C[0])
a.set(yticks=y,yticklabels=['Free space','Concrete 10','Concrete 30','Metal 30','Muscle 10','Muscle 30','Soil 10','Soil 30'],xlabel='Worst S₁₁ (dB)')
b.barh(y,r.rad433,color='#b7cedb',label='Radiation');b.barh(y,r.total433,color=C[0],height=.45,label='Total')
b.set(yticks=[],xlabel='Efficiency at 433 MHz (%)',xlim=(0,100));b.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
for i in [a,b]:i.invert_yaxis()
save('power')
a,b=pair(3)
d=pd.read_csv('results/loo.csv')
for ax,key,title in [(a,'ridge','Standardized ridge'),(b,'scaled','Electrical length only')]:
    ax.plot([420,446],[420,446],'--',color='gray')
    ax.scatter(d.actual,d[key],s=19,c=np.where(d.actual.isin([420,446]),C[2],C[1]))
    ax.set(xlabel='Recorded resonance (MHz)',ylabel='Prediction (MHz)',title=title,ylim=(399,470))
save('resonance')
