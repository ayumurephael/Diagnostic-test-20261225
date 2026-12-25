"""MR-TRACE calibration on 6 x T aligned level logits, without labels.

predict(z)                 uses the whole series only (offline).
predict(z, train_length=L) adds information from uncontaminated model windows.
'Uncontaminated' refers to model receptive fields not crossing the time
boundary. Training examples can still include anomalies.
"""
import numpy as np
from legacy import D, safe_end


def _stats(x):
    # Equivalent to log E exp(x) and log E exp(2x).
    h = x.max()
    if abs(h) < 300:
        u = np.exp(x)
        return h, np.log(u.mean()), np.log((u*u).mean())
    u = np.exp(x-h)
    return h, h+np.log(u.mean()), 2*h+np.log((u*u).mean())


def _sp(x):
    return np.log1p(np.exp(x)) if np.max(x) < 700 else np.logaddexp(0., x)


def _references(z, L=None, blocks=8):
    n = z.shape[1]
    if L is not None and (not isinstance(L, (int, np.integer)) or not 0 < L < n):
        raise ValueError('Require integer training length in (0, T)')
    ds = np.array(D)
    ok = (n+ds-1)//ds >= blocks*2048
    end = np.zeros(6, dtype=int) if L is None else np.array([safe_end(n,L,d) for d in ds])
    whole = np.zeros((6,3))
    train = np.zeros((6,3))
    for i,row in enumerate(z):
        if ok[i]:
            whole[i] = np.median([_stats(t) for t in np.array_split(row,blocks)],axis=0)
        if end[i]:
            train[i] = _stats(row[:end[i]])
    return ok, end, whole, train


def _active(stats, valid):
    if not valid.any():
        return False
    lp = stats[valid,1]
    return bool(np.max(lp) > 700 or np.exp(lp).mean() > 1.)


def _mild(z):
    sd = z.std(axis=1)
    scale = np.maximum(1., sd/max(float(np.median(sd)), 1e-10))
    u = np.sort(_sp(z/scale[:,None]), axis=0)
    return (u[1:-1].sum(0) + .5*(u[0]+u[-1]))/5.


def _adjust(z, h, energy, release=True):
    above = np.maximum(0., z - h[:,None])
    discount = np.exp(-above) if release else 1.
    u = z - np.maximum(0.,h[:,None]) - energy[:,None]*discount
    return _sp(u).mean(0)


def score_all(z, L=None, blocks=8):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim!=2 or z.shape[0]!=6 or not z.shape[1] or not np.isfinite(z).all():
        raise ValueError('Expected six finite rows, ordered 1,2,4,8,16,32')
    ok, end, wh, tr = _references(z,L,blocks)
    has = end>0
    a = _sp(wh[:,2])*ok
    b = _sp(tr[:,2])*has
    hm = wh[:,0]
    ht = tr[:,0]
    h = np.where(has,ht,hm)
    c = np.where(ok & has,(a+b)/2,np.where(has,b,a))
    use_s = _active(wh,ok)
    use_t = _active(tr,has)
    mild = _mild(z)
    scores = {'self': _adjust(z,hm,a) if use_s else mild}
    if L is not None:
        scores.update(prefix_ref=_adjust(z,ht,b) if use_t else mild,
                      joint=_adjust(z,h,c) if use_t else mild,
                      joint_static=_adjust(z,h,c,False) if use_t else mild)
    diag = dict(self_trigger=int(use_s), train_trigger=int(use_t),
                self_support=int(ok.sum()), train_support=int(has.sum()),
                both_support=int((has&ok).sum()))
    for i,d in enumerate(D):
        for name,val in [('self_ok',ok.astype(int)),('safe_end',end),
                         ('self_log_mean_odds',wh[:,1]),('train_log_mean_odds',tr[:,1]),
                         ('self_peak',hm),('train_peak',ht),('self_energy',a),
                         ('train_energy',b),('joint_peak',h),('joint_energy',c)]:
            diag[f'{name}_d{d}'] = val[i]
    return scores,diag


def predict(z,train_length=None):
    """Return one length-T score vector. No target labels or dataset IDs."""
    scores,_ = score_all(z,train_length)
    return scores['self' if train_length is None else 'joint']
