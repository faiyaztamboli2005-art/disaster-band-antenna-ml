"""FR-4 printed monopole in openEMS. Lengths in mm.
x = [Lr, Wr, margin, Lg, gap, cut]"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import EPS0
H,ER,TAND,FW=1.5,4.4,0.02,2.9
F=np.linspace(300e6,600e6,301)
ENV={'wet_soil':(25,0.01),'muscle':(56.9,0.81),'concrete':(6.0,0.05),'metal':None}
def simulate(x,path,res=4.0,nz=2,env=None,gap_env=30.0,ff=False,er=ER):
    Lr,Wr,m,Lg,gap,cut=x
    Wg=Wr+2*m; y0=Lg+gap; yt=y0+Lr; yb=yt+5; cw=cut*Wr/2; ch=0.2*Lr
    FDTD=openEMS(EndCriteria=1e-3,NrTS=300000); FDTD.SetGaussExcite(450e6,250e6); FDTD.SetBoundaryCond(['PML_8']*6)
    CSX=ContinuousStructure(); FDTD.SetCSX(CSX); g=CSX.GetGrid(); g.SetDeltaUnit(1e-3)
    met=CSX.AddMetal('cu')
    met.AddBox([-Wg/2,0,0],[Wg/2,Lg,0],priority=10)
    met.AddBox([-FW/2,0,H],[FW/2,y0,H],priority=10)
    met.AddBox([-Wr/2,y0+ch,H],[Wr/2,yt,H],priority=10)
    met.AddBox([-Wr/2+cw,y0,H],[Wr/2-cw,y0+ch,H],priority=10)
    CSX.AddMaterial('sub',epsilon=er,kappa=2*np.pi*433e6*EPS0*er*TAND).AddBox([-Wg/2,0,0],[Wg/2,yb,H],priority=1)
    port=FDTD.AddLumpedPort(1,50,[0,0,0],[0,0,H],'z',1.0,priority=12)
    ex=200.0; e_y=(yb/2-200,yb/2+200); zs=[]
    if env:
        z0=H+gap_env
        if env=='metal':
            CSX.AddMetal('env').AddBox([-ex,e_y[0],z0],[ex,e_y[1],z0],priority=8); zs=[z0]
        else:
            e,s=ENV[env]; CSX.AddMaterial('env',epsilon=e,kappa=s).AddBox([-ex,e_y[0],z0],[ex,e_y[1],z0+50],priority=2); zs=[z0,z0+50]
    big=12.0 if env else 30.0; A=260.0
    def axis(d,keys,lo,hi):
        k=[]
        for v in sorted(keys):
            if not k or v-k[-1]>=0.9: k.append(v)
        pts=[]
        for a,b in zip(k[:-1],k[1:]): pts+=list(np.linspace(a,b,max(1,int(np.ceil((b-a)/res-1e-9)))+1))
        g.AddLine(d,sorted(set(np.round(pts,5)))+[lo-A,hi+A]); g.SmoothMeshLines(d,big,1.4)
    X=max(Wg/2,ex if env else 0)
    axis('x',[-Wg/2,-Wr/2,-Wr/2+cw,-FW/2,0,FW/2,Wr/2-cw,Wr/2,Wg/2],-X,X)
    axis('y',[0,Lg,y0,y0+ch,yt,yb],min(0,e_y[0]) if env else 0,max(yb,e_y[1]) if env else yb)
    zk=list(np.linspace(0,H,nz+1))
    near=[-4,-1.5,H+1.5,H+4]
    g.AddLine('z',zk+[z for z in near if all(abs(z-e)>2 for e in zs)]+zs+[-A,max([H]+zs)+A]); g.SmoothMeshLines('z',big,1.45)
    nf=FDTD.CreateNF2FFBox() if ff else None
    FDTD.Run(path,cleanup=True,verbose=0,numThreads=int(__import__('os').environ.get('NT','0')))
    port.CalcPort(path,F,50); Z=port.uf_tot/port.if_tot
    out=dict(Z=Z)
    if nf:
        th=np.arange(0,181,5.0); ph=np.arange(0,361,10.0)
        for f0 in (406e6,433e6,460e6):
            j=np.argmin(abs(F-f0)); r=nf.CalcNF2FF(path,f0,th,ph,outfile=f'ff{int(f0/1e6)}.h5')
            Pinc=0.5*abs(port.uf_inc[j])**2/50; k=int(f0/1e6)
            out[f'eff{k}']=float(r.Prad[0]/port.P_acc[j]); out[f'realized{k}']=float(10*np.log10(r.Dmax[0]*r.Prad[0]/Pinc))
            out[f'E{k}']=r.E_norm[0]
    return out
if __name__=='__main__':
    name=sys.argv[1]; cfg=json.loads(sys.argv[2]); x=cfg.pop('x')
    o=simulate(x,f'/tmp/mono_{name}',**cfg)
    np.savez(f'{HERE}/runs/{name}.npz',x=np.array(x),**o)
