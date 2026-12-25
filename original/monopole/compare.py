from ml import *
X,G=load('runs/d*.npz'); print('n',len(X))
tr,te=train_test_split(np.arange(len(X)),test_size=64,random_state=42)
cands=[(n,t,p) for n in ['Ridge','k-nearest neighbours','Random forest','Extra trees','Gradient boosting','Support vector','Gaussian process','Neural network'] for t,p in [('dB',False)]]
cands+=[(n,'gamma',True) for n in ['Ridge','Extra trees','Support vector','Gaussian process','Neural network']]
res=[]
Ym=db(G[tr]).mean(0); res.append(dict(model='Mean curve',target='-',cv=None,test=score(G[te],np.tile(Ym,(len(te),1)))))
for n,t,p in cands:
    s=time.time()
    cv=[score(G[tr][b],fit_predict(n,t,p,X[tr][a],G[tr][a],X[tr][b])) for a,b in KFold(5,shuffle=True,random_state=0).split(tr)]
    cv={k:float(np.mean([c[k] for c in cv])) for k in cv[0]}
    test=score(G[te],fit_predict(n,t,p,X[tr],G[tr],X[te]))
    res.append(dict(model=n,target=t,cv=cv,test=test)); print(n,t,'cv',{k:round(v,3) for k,v in cv.items()},'test',{k:round(v,3) for k,v in test.items()},round(time.time()-s),flush=True)
json.dump(res,open('compare.json','w'),indent=1)
