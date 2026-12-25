"""Regression, protocol, numerical and report checks. Never modifies source artifacts."""
from evaluate import A, S, B, MET, np, sha, hit_stats, ranks, physical_weight
from html.parser import HTMLParser
from collections import Counter
from rules import scan, onset, sizes, evidence, infer
from scipy.special import logsumexp
import json, csv, hashlib

def rows(name):
    with (A/name).open(encoding='utf-8-sig') as fp: return list(csv.DictReader(fp))
def assert_close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
def test_arrays():
    g=np.random.default_rng(17)
    for L in [1,6,64]:
        z=g.normal(size=(3,8,L))
        centred=z-logsumexp(z,axis=1,keepdims=True)
        pooled=[]
        for k in sizes(L):
            s=np.stack([centred[:,:,p:p+k].mean(2) for p in range(L-k+1)]).max((0,1))
            pooled.append(evidence(s))
        assert_close(scan(z),np.mean(pooled,axis=0))
        assert_close(scan(z),scan(z+g.normal(size=(3,1,L))))
    z=g.normal(size=(3,8,64)); b=g.normal(size=(1,8,64)); d=g.normal(size=(1,8,64))
    bounds=np.array([[0,512],[128,640],[129,641]])
    w=physical_weight(bounds,64)
    direct=np.zeros_like(w)
    for t in range(641):
        ids=np.where((bounds[:,0]<=t)&(t<bounds[:,1]))[0]
        for i in ids: direct[i,(t-bounds[i,0])//8]+=1/(641*len(ids))
    assert_close(w,direct)
    args=g.normal(size=(3,8))
    v=infer(*args,z,bounds,b,d)
    perm=g.permutation(8)
    v2=infer(*args[:,perm],z[:,perm],bounds,b[:,perm],d[:,perm])
    assert len(v)==17
    for k in v:assert_close(v[k][perm],v2[k])
def check_files():
    for k,h in json.loads((A/'hashes.json').read_bytes()).items():
        p=B if k==B.name else (S/k if (S/k).exists() else A/k)
        assert sha(p)==h
    events=rows('events.csv')
    assert len(events)==75
    singles=[e for e in events if int(e['patches'])==1]
    assert len(singles)==12 and all(e['peak']==e['orig']==e['event_scan'] for e in singles)
    assert len(rows('channel_ranks.csv'))==8*29+51*35+123*11
    assert len(rows('paired_deltas.csv'))==96
    assert len(rows('mechanism_events.csv'))==75
    assert len(rows('mechanism.csv'))==36
    assert len(rows('metrics.csv'))==68
    roster=json.loads((S/'roster.json').read_bytes())
    metrics=rows('metrics.csv')
    ad={}
    with np.load(A/'scores.npz',allow_pickle=False) as f:
        assert len(f.files)==17*75
        changes=Counter()
        for r in metrics:
            if r['source']=='macro': continue
            i=['MSDS-direct','SWaT','WADI.A2'].index(r['source'])
            vec=[]
            for j,e in enumerate(roster[i]):
                y=np.isin(e['candidates'],e['targets'])
                t=[hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in e['candidates']]
                pred=f[f"{i}_{j}_{r['rule']}"]
                v=hit_stats(ranks(pred,t),y)
                vec.append(v)
                if np.any(v!=hit_stats(ranks(pred.round(12),t),y)):changes[r['rule']]+=1
            assert_close(np.mean(vec,0),[float(r[k]) for k in MET])
        print('Metric-sensitive changes after rounding each event score to 12 decimals:',dict(changes))
    print('Verified 1,275 score vectors, 75 events and all 51 per-source metric triples.')
class Verify(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack=[]
    def handle_starttag(self,tag,attrs):
        self.stack.append(tag)
        if tag=='a':
            assert (A.parent/dict(attrs)['href']).is_file()
    def handle_endtag(self,tag):
        assert self.stack.pop()==tag
if __name__=='__main__':
    test_arrays()
    check_files()
    v=Verify()
    v.feed((A/'fragment.html').read_text(encoding='utf-8'))
    assert not v.stack
    print('OK. Brute-force interval and overlap checks passed. HTML tags and links verified.')
