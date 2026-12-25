"""Per-channel evidence over dyadic time supports. No labels, reference adapters or source switches."""
import numpy as np
from scipy.stats import rankdata
from sklearn.covariance import OAS
def rank(x):
    return -np.log((rankdata(-np.array(x),method='average')-.5)/len(x))
def views(x,a,b):
    # Equal set of reference transitions for each scale, never use future events to estimate a null.
    left=x[max(0,a-512):a].astype('d')
    right=x[a:min(a+256,b)].astype('d')
    n=len(left);h=min(len(right),n//2)
    assert h>0
    raw=np.vstack([left,right])
    delta=np.diff(raw,axis=0,prepend=raw[:1])
    def sum0(v):
        return np.pad(np.cumsum(v,axis=0),((1,0),(0,0)))
    def area(v,k):
        z=sum0(v)
        return z[k:]-z[:-k]
    def rare(v):
        mask=np.isfinite(v);ok=np.where(mask,v,0.)
        vs=[]
        for i in range(h.bit_length()):
            k=1<<i
            count=area(mask,k);mu=area(ok,k)/count.clip(1)
            valid=(count[k:]==k)&(count[:-k]==k)
            z=abs(mu[k:]-mu[:-k]); idx=n-k
            history=z[:n-2*k+1];keep=valid[:len(history)]
            assert len(history)<=idx
            eps=1e-8*np.maximum(1,np.max(abs(ok),axis=0))
            p=(1+np.sum((history>=z[idx]-eps)&keep,axis=0))/(1+keep.sum(0))
            vs.append(np.where(valid[idx],-np.log(p),0.))
        return np.mean(vs,axis=0)
    # Shrink the multichannel covariance estimated only on local history.
    def innovations(src):
        ok=np.isfinite(src);v=np.where(ok,src,0)
        m=v[:n].sum(0)/ok[:n].sum(0).clip(1)
        y=np.where(ok,src-m,0.)
        y/=np.maximum(np.sqrt(np.mean(y[:n]**2,axis=0)),np.maximum(1,np.max(np.abs(v[:n]),0))*1e-8)
        z=np.clip(y,-30,30)
        cov=OAS(assume_centered=True).fit(z[:n]).covariance_
        K=np.linalg.inv(cov+np.eye(cov.shape[0])*1e-8)
        return np.where(ok,(z@K)/K.diagonal(),np.nan)
    return dict(level=rare(raw),flux=rare(abs(delta)),resid=rare(innovations(raw)),
                step=rare(delta),energy=rare(abs(innovations(delta))))
def offsets(x,a,b):
    shift=min(8,max(1,(b-a)//4))
    return {key:{name:v.tolist() for name,v in views(x,a+o,b).items()} for key,o in [('center',0),('early',-shift),('late',shift)] if 2<=a+o<b}
if __name__=='__main__':
    from params import panels,emit
    result={}
    for i,s,x,t,ref,rows in panels():
        for j,e in enumerate(rows):
            a,b=e['start'],e['stop']
            values=offsets(x,a,b) if i<3 else {'center':{k:v.tolist() for k,v in views(x,a,b).items()}}
            result[f'{i}_{j}']=values
        print(s,len(rows),len(ref),flush=True)
    emit('history.json',result)
