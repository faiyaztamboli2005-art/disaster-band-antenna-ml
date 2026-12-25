"""Reconstructed probe-fed patch in openEMS. usage: python model.py name json_params
Geometry is an assumption: rectangular patch, finite ground, no notch."""
import sys, os, json, numpy as np, time
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import EPS0
P=dict(L=162.0,W=60.772,h=1.504,er=4.876,tand=0.02,fx=-25.0,fy=0.0,margin=40.0,
       res=5.0,nz=3,env=None,gap=10.0,thick=50.0,end=1e-3,ff=True)
name=sys.argv[1]; P.update(json.loads(sys.argv[2]))
ENV={'wet_soil':(25,0.01),'muscle':(56.9,0.81),'concrete':(6.0,0.05),'metal':None}
L,W,h=P['L'],P['W'],P['h']; gx,gy=L/2+P['margin'],W/2+P['margin']
FDTD=openEMS(EndCriteria=P['end'],NrTS=600000)
FDTD.SetGaussExcite(450e6,200e6); FDTD.SetBoundaryCond(['PML_8']*6)
CSX=ContinuousStructure(); FDTD.SetCSX(CSX); g=CSX.GetGrid(); g.SetDeltaUnit(1e-3)
CSX.AddMetal('patch').AddBox([-L/2,-W/2,h],[L/2,W/2,h],priority=10)
CSX.AddMetal('gnd').AddBox([-gx,-gy,0],[gx,gy,0],priority=10)
CSX.AddMaterial('sub',epsilon=P['er'],kappa=2*np.pi*433e6*EPS0*P['er']*P['tand']).AddBox([-gx,-gy,0],[gx,gy,h],priority=1)
port=FDTD.AddLumpedPort(1,50,[P['fx'],P['fy'],0],[P['fx'],P['fy'],h],'z',1.0,priority=5)
# environment block: finite slab 400 x 300 mm, in front of the patch or behind the ground plane
ex,ey=200.0,150.0; zlo,zhi=0.0,h; zextra=[]
if P['env']:
    mat,side=P['env']
    z0,z1=(h+P['gap'],h+P['gap']+P['thick']) if side=='front' else (-P['gap']-P['thick'],-P['gap'])
    if mat=='metal':
        z1=z0 if side=='front' else z1; z0=z1 if side=='back' else z0
        CSX.AddMetal('env').AddBox([-ex,-ey,z0],[ex,ey,z1],priority=8)
    else:
        er,s=ENV[mat]; CSX.AddMaterial('env',epsilon=er,kappa=s).AddBox([-ex,-ey,z0],[ex,ey,z1],priority=2)
    zextra=[z0,z1]; zlo=min(zlo,z0); zhi=max(zhi,z1)
r=P['res']; A=300.0
X=max(gx,ex if P['env'] else 0); Y=max(gy,ey if P['env'] else 0)
def fine(half,edges): 
    return list(np.arange(-half-2*r,half+2*r+0.1,r))+edges
def clean(v,mn):
    v=sorted(v); out=[v[0]]
    for a in v[1:]:
        if a-out[-1]>=mn: out.append(a)
    return out
def axis(d,half,outer,pe,feed):
    er_=min(r,4.0)
    keys=sorted(set([-half,-pe-er_*2/3,-pe+er_/3,feed,pe-er_/3,pe+er_*2/3,half]))
    pts=[]
    for a_,b_ in zip(keys[:-1],keys[1:]):
        pts+=list(np.linspace(a_,b_,max(1,int(np.ceil((b_-a_)/r-1e-9)))+1))
    g.AddLine(d,sorted(set(np.round(pts,6)))+[-outer-A,outer+A])
    g.SmoothMeshLines(d,12.0 if P["env"] or P.get("fineair") else 35.0,1.4)
axis('x',gx,X,L/2,P['fx']); axis('y',gy,Y,W/2,P['fy'])
zk=list(np.linspace(0,h,P['nz']+1))
near=[-6,-3,-1.2,h+1.2,h+3,h+6]
zs=zk+[z for z in near if all(abs(z-e)>1.5 for e in zextra)]+zextra
g.AddLine('z',zs+[zlo-A,zhi+A])
g.SmoothMeshLines('z',(12.0 if P["env"] or P.get("fineair") else 35.0),1.45)
nf=FDTD.CreateNF2FFBox() if P['ff'] else None
path=os.path.join(os.path.dirname(os.path.abspath(__file__)),'runs',name); t=time.time()
FDTD.Run(path,cleanup=True,verbose=0)
f=np.linspace(300e6,560e6,2601); port.CalcPort(path,f,50)
s=port.uf_ref/port.uf_inc; db=20*np.log10(np.abs(s)); Z=port.uf_tot/port.if_tot
i=db.argmin(); j=np.argmin(np.abs(f-433e6))
o=dict(name=name,**P,fr_MHz=f[i]/1e6,s11_min=db[i],s11_433=db[j],vswr_433=(1+abs(s[j]))/(1-abs(s[j])),R433=Z[j].real,X433=Z[j].imag,
       cells=int(np.prod([len(g.GetLines(d))-1 for d in 'xyz'])),seconds=round(time.time()-t))
np.savez(path+'.npz',f=f,s11=db,Z=Z)
if nf:
    th=np.arange(0,181,3.0); ph=np.arange(0,361,5.0)
    res=nf.CalcNF2FF(path,433e6,th,ph,center=[0,0,h/2*1e-3])
    Pinc=0.5*abs(port.uf_inc[j])**2/50; Pacc=port.P_acc[j]
    o.update(eff=float(res.Prad[0]/Pacc),gain_dBi=float(10*np.log10(res.Dmax[0]*res.Prad[0]/Pacc)),
             realized_dBi=float(10*np.log10(res.Dmax[0]*res.Prad[0]/Pinc)))
    np.savez(path+'_ff.npz',E=res.E_norm[0],th=th,ph=ph)
json.dump(o,open(path+'.json','w'),default=float)
print(json.dumps(o,default=float))
