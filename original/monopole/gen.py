import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, sys, os, time, multiprocessing as mp
os.environ['NT']='1'
from scipy.stats import qmc
import mono
LO=np.array([90,30,3,60,1,0.0]); HI=np.array([200,150,40,170,20,0.7])
def one(a):
    i,x=a; p=f'{HERE}/runs/d{i:03d}.npz'
    if os.path.exists(p): return
    try:
        o=mono.simulate(list(x),f'/tmp/mono_d{i}'); np.savez(p,x=x,**o)
    except Exception as e: print(i,e,flush=True)
if __name__=='__main__':
    X=LO+qmc.LatinHypercube(6,seed=1).random(320)*(HI-LO)
    with mp.Pool(2) as pool:
        for k,_ in enumerate(pool.imap_unordered(one,list(enumerate(X)))):
            if k%40==0: print(k,time.strftime('%T'),flush=True)
    print('DONE',flush=True)
