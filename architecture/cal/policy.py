"""Frozen, label-free transforms. No file, source, label or train metadata."""
import numpy as np
from scipy.special import ndtr
import calibrate as c
import grid
D=np.array(c.D)
SP=c._sp

def restored(level,n):
    return np.stack([grid._restore(level['z'+str(d)],n,d) for d in D])

def penalties(z):
    ok,_,w,_=c._references(z)
    H=w[:,0]; U=w[:,1]; V=w[:,2]
    on=c._active(w,ok)
    E=SP(V)*ok
    release=np.exp(-np.maximum(0,z-H[:,None]))
    primary=np.maximum(H,0)[:,None]+E[:,None]*release
    return on,ok,H,U,V,E,release,primary

def mild(z):
    a=z.std(axis=1)
    return SP(z/np.maximum(1.,a/max(np.median(a),1.e-10))[:,None])

def counter(level,z):
    n=z.shape[1]
    on,ok,H,U,V,E,rel,pen=penalties(z)
    low=c._mild(z)
    base=SP(z)
    strong=SP(z-np.maximum(H,0)[:,None]-E[:,None]*rel)
    selfscore=strong.mean(0) if on else low
    np.testing.assert_array_equal(selfscore,c.predict(z))
    np.testing.assert_array_equal(selfscore,grid._fuse(z))
    out=dict(native=z[0],base=base.mean(0),self=selfscore,mild=low,strong=strong.mean(0))
    def deduct(key,offset):
        if offset.ndim==1:offset=offset[:,None]
        out[key]=SP(z-offset).mean(0) if on else low
    h=np.maximum(H,0)
    deduct('static',h+E)
    deduct('peak',h)
    deduct('energy',E)
    deduct('release',E[:,None]*rel)
    deduct('first',np.maximum(0,U))
    deduct('rms',np.maximum(0,V)*.5)
    deduct('second',np.maximum(0,V))
    deduct('risk',np.maximum(0,V/2+np.log(100)/2)*ok)
    for key in ['strong','self','mild','peak','energy','static','release']:
        yield key,out.pop(key)
    for k,a in out.items():yield k,a
    if on:
        centered=SP(z-U[:,None]).mean(0)
    else: centered=low
    yield 'typical',centered
    # No reference-dependent accept/reject step.
    odds=np.exp(z)
    yield 'mass',(odds/odds.mean(1,keepdims=True)).mean(0)
    yield 'unit',SP(z-np.log(odds.mean(1,keepdims=True))).mean(0)
    # Compute the published strong gate from raw (pre-max) grids.
    w=np.zeros((6,3))
    for i,d in enumerate(D):
        row=level[f'z{d}']
        if ok[i]:w[i]=np.median([c._stats(v) for v in np.array_split(row,8)],axis=0)
    raw_score=c._adjust(z,w[:,0],SP(w[:,2])*ok)
    yield 'pre_stats',raw_score if c._active(w,ok) else low
    yield 'pre_moments',raw_score if on else low
    yield 'pre_gate',strong.mean(0) if c._active(w,ok) else low
    for i,d in enumerate(D):
        yield 'only_'+str(d),z[i]
        # fixed gate and original scales on remaining rows; recompute ordering only
        mat=np.delete(strong if on else mild(z),i,axis=0)
        if on:q=mat.mean(0)
        else:
            s=np.sort(mat,axis=0)
            q=(s[1:-1].sum(0)+.5*(s[0]+s[-1]))/4
        yield 'drop_'+str(d),q

def survival(row,d):
    n=len(row)
    s=np.sort(row)
    full=n-np.searchsorted(s,row,'left')
    p=full/n
    leave=np.empty(n)
    purge=np.empty(n)
    # Guard restores no same-model receptive field overlaps at each scale,
    # conservatively using a full window + 12d of maximum support.
    for part in np.array_split(np.arange(n),8):
        a,b=int(part[0]),int(part[-1])+1
        for out,gap in ((leave,0),(purge,(2048+12)*d)):
            lo,hi=max(0,a-gap),min(n,b+gap)
            m=n-hi+lo
            if m==0:
                out[a:b]=1.
                continue
            local=np.sort(row[lo:hi])
            cnt=full[a:b]-(hi-lo-np.searchsorted(local,row[a:b],'left'))
            out[a:b]=(1.+cnt)/(m+1.)
    q1,q2,q3,high=np.quantile(row,[.25,.5,.75,.95])
    sd=row.std()
    span=q3-q1
    gauss=ndtr((row.mean()-row)/sd) if sd>1.e-10 else p
    robust=ndtr((q2-row)*(1.3489795003921634/span)) if span>1.e-10 else p
    if span>1.e-10:
        t=-np.log(-np.log([.25,.5,.75]))
        gumbel=-np.expm1(-np.exp(np.clip(-((row-q2)*(t[2]-t[0])/span+t[1]),-700,700)))
    else:gumbel=p
    # Preserve the empirical body and extend the upper tail with a fitted exponential.
    tail=row>high
    pot=p.copy()
    if np.any(tail):
        x=row[tail]-high
        pot[tail]=tail.mean()*np.exp(-x/x.mean())
    return np.stack((p,leave,purge,gauss,robust,gumbel,pot)).clip(1.e-15,1.)

def alternative(z):
    on,_,_,_,_,_,_,_=penalties(z)
    weak=c._mild(z)
    ps=np.stack([survival(r,d) for r,d in zip(z,D)],axis=1)
    for method,p in zip(['rank','leave','purge','gauss','robust','gumbel','pot'],ps):
        a=-np.log(p).mean(0)
        yield method,a,p
        yield method+'_gate',a if on else weak,None
    r=ps[0]
    yield 'bonf',-np.log(np.minimum(1.,6*r.min(0))),None
    yield 'evalue',(.5/np.sqrt(r)).mean(0),None
    yield 'cauchy',np.tan(np.pi*(.5-np.clip(r,1/z.shape[1]/2,1-1/z.shape[1]/2))).mean(0),None