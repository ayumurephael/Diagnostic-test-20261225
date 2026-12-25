"""Post-hoc attribution. This code cannot access identities or labels."""
import numpy as np
from scipy.special import logsumexp
from rules import sizes, evidence, scan


def factorial(base):
    centred = base - logsumexp(base, axis=1, keepdims=True)
    conditional = (logsumexp(centred,axis=2)-np.log(base.shape[2])).max(0)
    acc = np.pad(base.cumsum(axis=2),((0,0),(0,0),(1,0)))
    scans = [evidence(((acc[:,:,k:]-acc[:,:,:-k])/k).max(axis=(0,2))) for k in sizes(base.shape[2])]
    lme = (logsumexp(base,axis=2)-np.log(base.shape[2])).max(0)
    return dict(raw_lme=lme, centred_lme=conditional, raw_scan=np.mean(scans,0), centred_scan=scan(base))
