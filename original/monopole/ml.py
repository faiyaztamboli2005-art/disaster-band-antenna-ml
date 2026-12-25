import numpy as np, glob, json, time, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor as KNN
from sklearn.ensemble import RandomForestRegressor as RF, ExtraTreesRegressor as ET, HistGradientBoostingRegressor as HGB
from sklearn.multioutput import MultiOutputRegressor as MO
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.neural_network import MLPRegressor as MLP
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
F=np.linspace(300,600,301); SUB=np.arange(0,301,5); FS=F[SUB]
B1=(FS>=380)&(FS<=470)
def load(pat):
    X,Z=[],[]
    for p in sorted(glob.glob(pat)):
        d=np.load(p); X.append(d['x']); Z.append(d['Z'])
    X=np.array(X); G=(np.array(Z)[:,SUB]-50)/(np.array(Z)[:,SUB]+50); return X,G
db=lambda G:20*np.log10(np.clip(np.abs(G),10**(-35/20),1))
def feats(X,phys):
    if not phys: return X
    Lr,Wr,m,Lg,gap,cut=X.T
    return np.c_[X,1/(Lr+gap),1/(Lr+Lg+gap),Wr/Lr,(Wr+2*m)/Lg,Lr*Wr,gap/(Wr+1)]
def build(name):
    if name=='Ridge': return RidgeCV(np.logspace(-3,3,19))
    if name=='k-nearest neighbours': return KNN(6,weights='distance')
    if name=='Random forest': return RF(300,random_state=0,n_jobs=-1)
    if name=='Extra trees': return ET(300,random_state=0,n_jobs=-1)
    if name=='Gradient boosting': return MO(HGB(max_iter=150,learning_rate=0.06,random_state=0))
    if name=='Support vector': return MO(SVR(C=10,epsilon=0.02,gamma='scale'))
    if name=='Gaussian process': return GPR(C(1)*Matern([2]*NF,(0.1,100),nu=2.5)+WhiteKernel(1e-2,(1e-5,1)),normalize_y=True)
    if name=='Neural network': return MLP(hidden_layer_sizes=(128,128,128),alpha=1e-3,max_iter=3000,random_state=0)
def fit_predict(name,target,phys,Xtr,Gtr,Xte):
    global NF
    A,B=feats(Xtr,phys),feats(Xte,phys); NF=A.shape[1]
    sc=StandardScaler().fit(A); A,B=sc.transform(A),sc.transform(B)
    if target=='dB':
        Y=db(Gtr); mu=Y.mean(); s=Y.std()
        return build(name).fit(A,(Y-mu)/s).predict(B)*s+mu
    Y=np.c_[Gtr.real,Gtr.imag]; pc=PCA(24,random_state=0).fit(Y)
    T=pc.transform(Y); s=T.std()
    if name=='Neural network': P=pc.inverse_transform(np.mean([MLP(hidden_layer_sizes=(128,128,128),alpha=1e-3,max_iter=3000,random_state=k).fit(A,T/s).predict(B) for k in range(3)],0)*s)
    else: P=pc.inverse_transform(build(name).fit(A,T/s).predict(B)*s)
    n=len(FS); return db(P[:,:n]+1j*P[:,n:])
def score(G,P):
    Y=db(G); w=lambda A:A[:,B1].max(1)
    return dict(curve_MAE=float(np.abs(P-Y).mean()),R2=float(1-((P-Y)**2).sum()/((Y-Y.mean(0))**2).sum()),band_worst_MAE=float(np.abs(w(P)-w(Y)).mean()))
