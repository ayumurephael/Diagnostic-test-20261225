"""Label-free frozen inference on one event. See PLAN.md for all fixed comparisons."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata


def evidence(x, axis=0):
    return -np.log((rankdata(-np.asarray(x), method='average', axis=axis) - .5) / x.shape[axis])


def sizes(n):
    return sorted({2**j for j in range(int(n).bit_length())} | {n})


def onset(block):
    """Near-boundary deltas. Use channel-centred logits and audit shift invariance."""
    assert block.shape[0] == 1
    z = block[0]
    l = z - logsumexp(z, axis=0, keepdims=True)
    q, u = [], []
    for k in sizes(z.shape[1]-32):
        post = l[:, 32:32+k].mean(axis=1)
        pre = l[:, 32-k:32].mean(axis=1)
        direct = z[:, 32:32+k].mean(1) - z[:, 32-k:32].mean(1)
        np.testing.assert_allclose((post-pre)-(post-pre)[0], direct-direct[0], atol=1e-10)
        # Rank the algebraically identical uncentred quantity to preserve exact ties.
        q.append(evidence(direct))
        u.append(evidence(z[:, 32:32+k].mean(1)))
    return np.mean(q, 0), np.mean(u, 0)


def physical_weight(bounds, n):
    lo = bounds[:, 0].min()
    duration = int(bounds[:, 1].max() - lo)
    cover = np.zeros(duration)
    for start, stop in bounds-lo:
        cover[start:stop] += 1
    assert cover.min() > 0
    t = np.r_[0, np.cumsum(1/cover)]
    edges = np.minimum(bounds[:, :1] + 8*np.arange(n+1), bounds[:, 1:]) - lo
    w = np.diff(t[edges], axis=1) / duration
    assert (w > 0).all() and np.isclose(w.sum(), 1.)
    return w


def scan(z):
    l = z - logsumexp(z, axis=1, keepdims=True)
    acc = np.pad(l.cumsum(axis=2), ((0, 0), (0, 0), (1, 0)))
    scores = []
    for k in sizes(z.shape[2]):
        avg = (acc[:, :, k:] - acc[:, :, :-k]) / k
        scores.append(evidence(avg.max(axis=(0, 2))))
    return np.mean(scores, 0)


def decorrelate(views):
    centred = views - views.mean(1, keepdims=True)
    norm = np.linalg.norm(centred, axis=1, keepdims=True)
    unit = np.divide(centred, norm, where=norm>1e-12, out=np.zeros_like(centred))
    corr = (unit @ unit.T).clip(0,1)
    np.fill_diagonal(corr, 0)
    return np.average(views, 0, weights=1/(1+corr.sum(1)))


def recover_rank(orig, bridge):
    c = len(orig)
    r = 2*bridge - evidence(orig)
    # Convert to an exact half-rank to prevent roundoff from breaking tied rarity values.
    h = np.exp(-r)*c
    hh = np.round(2*h)/2
    np.testing.assert_allclose(h, hh, atol=1e-10, rtol=0)
    ans = -np.log(hh/c)
    np.testing.assert_allclose(ans, evidence(ans), atol=1e-10, rtol=0)
    return ans


def infer(orig, sym, rarity_evidence, base, bounds, boundary, diff):
    """No reference to candidate identifiers, source, event identifiers or labels."""
    o, b, r = evidence(orig), evidence(sym), rarity_evidence
    e = np.stack([o, b, r])
    p = e.mean(0)
    q, u = onset(boundary)
    qd, _ = onset(diff)
    v = np.einsum('wcp,wp->c', evidence(base, 1), physical_weight(bounds, base.shape[2]))
    sc = scan(base)
    peak = base.max((0, 2))
    return dict(orig=orig, peak=peak, paired=p,
                onset=(3*p+q)/4, post=(3*p+u)/4, onset_diff=(3*p+(q+qd)/2)/4,
                change_only=q, balanced=((o+b)/2+q+r)/3, agreement=np.median(e, 0),
                sym_stat=(b+r)/2, event_vote=v, event_scan=sc, scan_paired=(evidence(sc)+b+r)/3,
                peak_paired=(evidence(peak)+b+r)/3, reliability=decorrelate(e),
                early_paired=(u+b+r)/3, history_weighted=(o+b+2*r)/4)
