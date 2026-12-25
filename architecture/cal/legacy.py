"""Offline MR-TRACE-19k two-stage calibration, only six restored level logits."""
import numpy as np

D=(1,2,4,8,16,32)

def safe_end(n,L,d):
    """Exclusive cutoff in restored time, accounting for 2048 x 512 windows
    and 12d coverage of the averaged cached logits. An empty slice means
    the stored forward does not isolate a prefix at this scale."""
    if L//d < 2048:
        return 0
    first_bad = min(max(0,(n+d-1)//d-2048), ((L//d-2048)//512+1)*512)
    return first_bad if d==1 else max(0,(first_bad-7)*d)

def prepare(z,L):
    z=np.asarray(z,float)
    if z.ndim!=2 or z.shape[0]!=6 or not np.isfinite(z).all():
        raise ValueError('Expected six finite logit rows in order 1,2,4,8,16,32.')
    n=z.shape[1]
    if not isinstance(L,(int,np.integer)) or not 0<L<n:
        raise ValueError('Expected 0 < training length < T')
    d=np.array(D)
    ok=(n+d-1)//d>=8*2048
    b=np.zeros(6)
    if ok.any():
        qs=[np.quantile(v,.99,axis=1) for v in np.array_split(z[ok],8,axis=1)]
        b[ok]=np.maximum(np.median(qs,axis=0),0.)
    sd=z.std(axis=1)
    f=np.maximum(1.,sd/max(float(np.median(sd)),1e-10))
    ends=np.array([safe_end(n,L,d) for d in D])
    return z,b,f,ends

def train_bias(u,ends,q=.99):
    return np.array([max(float(np.quantile(row[:end],q)),0.) if end else 0. for row,end in zip(u,ends)])

def merge(u,half=False):
    s=np.logaddexp(0.,u)
    if not half: return s.mean(0)
    v=np.sort(s,axis=0)
    return (v[1:-1].sum(0)+.5*(v[0]+v[-1]))/5.

def fuse_restored(z,L,mode='sequential'):
    """Score one complete series, using raw aligned level logits. No labels.
    Modes: native, self, prefix, sequential, add, confirm, shared, prefix2,
    route, route2, route25, prefix2_keep, prefix25_keep, confirm_skip.
    'confirm' and 'shared' keep the first stage on scales
    with no safe training support. 'route2' and 'route25' are controls.
    """
    z,b,f,e=prepare(z,L)
    use=bool(np.any(b>0))
    if mode=='native':
        return merge(z)
    u=z-b[:,None] if use else z/f[:,None]
    if mode=='self':
        return merge(u,not use)
    if mode=='sequential':
        return merge(u-train_bias(u,e)[:,None],not use)
    p=train_bias(z,e)
    if mode in ('prefix','prefix2'):
        factor=1 if mode=='prefix' else 2
        return merge(z-factor*p[:,None])
    if mode=='add':
        offset=b+p
    elif mode=='confirm':
        offset=np.where(e>0,p+np.minimum(b,p),b)
    elif mode=='shared':
        offset=np.where(e>0,2*np.minimum(b,p),b)
    elif mode in ('route','route2','route25'):
        offset={'route':1.,'route2':2.,'route25':2.5}[mode]*p
    elif mode in ('prefix2_keep','prefix25_keep'):
        offset=np.where(e>0,(2 if mode=='prefix2_keep' else 2.5)*p,b)
    elif mode=='confirm_skip':
        offset=p+np.minimum(b,p)
    else:
        raise ValueError('Unknown calibration mode')
    v=(z-offset[:,None]) if use else (z-offset[:,None])/f[:,None]
    return merge(v,not use)
