from pathlib import Path
import sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import log_softmax
from app.experiment import *
from app.plan import *
from app.readout import *
from app.collect import save,score_cache
def main():
    rng=np.random.default_rng(903)
    z=rng.normal(size=(2,3,11,23));shift=rng.normal(size=(2,3,1,23))
    for k in CAL:
        y=calibrate(z,k)
        assert y.shape==z.shape and np.isfinite(y).all()
        assert np.isfinite(calibrate(np.zeros_like(z),k)).all()
        if k!='raw':np.testing.assert_allclose(y,calibrate(z+shift,k),atol=1e-11,rtol=1e-9)
    r=roster()
    for j in JOBS.values():
        for e in r:
            s,w=bounds(e['start'],e['stop'],e['stop']+40,j)
            assert all(0<=l<h and h-l<=512 for l,h in w)
    f=np.load(ROOT/'results/locked/events.npz')
    g=dict(np.load(ROOT/'results/wide/events.npz'))
    k1=f['keys'].tolist();k2=g['keys'].tolist()
    common=sorted(set(k1)&set(k2))
    for key in ['scores','rank','top','ties']:
        np.testing.assert_array_equal(f[key][:,[k1.index(c) for c in common]],g[key][:,[k2.index(c) for c in common]])
    assert len(k1)==148 and len(k2)==10560 and len(common)==48
    # A second, scalar implementation uses explicit sorting, exact recurrence, independent tie ranking.
    count=0
    with zipfile.ZipFile(RECORD) as z:
        for ix,e in enumerate(r):
            d=read(z,e,'polarity')
            b=int((e['start']-d['bounds'][0,0])//8)
            a=d['block'][0,1:,:,max(0,b-4):b+8].astype(float)
            values=np.sort(a,axis=1)
            for name,x in [('top2',a-values[:,-2:,:].mean(1,keepdims=True)),('second',a-values[:,-2:-1,:]),('lse4',log_softmax(4*a,axis=1)/4),('max',a-values[:,-1:,:]),('raw',a),('mean',a-a.mean(1,keepdims=True))]:
                q=x.max(-1)
                for kind,s in [('avg',(q[0]*(1.0/3)+q[1]*(1.0/3)+q[2]*(1.0/3))),('ema60',.6*q[0]+.4*(.6*q[1]+.4*q[2]))]:
                    name2=f'polarity/4x8/{name}/max/{kind}'
                    col=k2.index(name2)
                    idx=sorted(range(len(s)),key=lambda i:(-s[i],hashlib.sha256(f"{e['release']}|{e['recording']}|{e['candidates'][i]}".encode()).hexdigest()))
                    t=[j+1 for j,i in enumerate(idx) if e['candidates'][i] in e['targets']]
                    met=100*np.array([1/t[0],int(t[0]==1),sum(i<=3 for i in t)/len(t)])
                    assert list(g['top'][ix,col])==idx[:3],(ix,name2)
                    np.testing.assert_allclose(g['scores'][ix,col],met,atol=1e-12,rtol=0)
                    count+=1
    print(len(CAL),'calibrators;',len(common),'overlap rules;',count,'independent event comparisons;',len(JOBS),'window protocols. PASS')
    # Exercise the actual downstream cache reader with one archived full-ATF job.
    job=JOBS['polarity']
    with tempfile.TemporaryDirectory() as td,zipfile.ZipFile(RECORD) as z:
        root=Path(td);stamp=root/'runtime.json';stamp.write_text('{}');receipt=sha(stamp)
        for e in r:
            d=read(z,e,'polarity');save(root/job.name/(uid(e)+'.npz'),block=d['block'],bounds=d['bounds'],anchor=e['start'],drift=0.,recipe=json.dumps(job.export(),sort_keys=True,ensure_ascii=False),signature=receipt)
        score_cache([job],root,root/'scores','pilot')
        with np.load(root/'scores'/job.name/'events.npz') as cache_reader:
            ev=dict(cache_reader)
        a=ev['keys'].tolist()
        for key in set(a)&set(k2):np.testing.assert_array_equal(ev['scores'][:,a.index(key)],g['scores'][:,k2.index(key)])
        print('cache scoring path PASS')
if __name__=='__main__':main()
