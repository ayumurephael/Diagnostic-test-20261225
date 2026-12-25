"""Two non-negative logistic readouts trained solely on the synthetic validation split."""
import numpy as np, json,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from pathlib import Path
def matrix(split,post):
    with np.load(split+'.npz') as z:
        pack=[]
        for d in (1,2,4,8,16,32):
            v=z['full'+str(d)]
            if post and d>1:
                a=np.pad(v[:,::d],((0,0),(6,6)),constant_values=-np.inf)
                b=np.lib.stride_tricks.sliding_window_view(a,12,axis=1).max(-1)
                v=np.repeat(b,d,axis=1)[:,d//2:d//2+2048]
            pack.append(v[z['m']])
        return np.array(pack).astype('d').T,z['y'][z['m']].astype('d')
def AP(y,z):
    idx=np.argsort(-z)
    j=np.flatnonzero(np.r_[np.diff(z[idx])!=0,True]);tp=np.cumsum(y[idx])[j]
    return np.sum(np.diff(np.r_[0,tp])*tp/(j+1))/tp[-1]
def nll(y,z):
    return (np.logaddexp(0,z)-z*y).mean()
rows=[]
for post in (False,True):
    X,y=matrix('validation',post)
    def loss(w):
        z=X@w[:6]+w[-1];r=expit(z)-y
        return nll(y,z),np.r_[X.T@r/len(y),r.mean()]
    res=minimize(loss,[1/6]*6+[0],jac=True,bounds=[(0,None)]*6+[(None,None)],tol=1e-10,method='L-BFGS-B')
    assert res.success,res.message
    A,b=res.x[:6],res.x[-1]
    x,t=matrix('test',post)
    z=x@A+b
    rows.append(dict(after=post,coef=A.tolist(),bias=b,AP=AP(t,z),AP0=AP(t,np.logaddexp(0,x).mean(1)),nll=nll(t,z),train_nll=res.fun))
Path('joint.json').write_text(json.dumps(rows,indent=2))
print(rows)
