"""Verify every derived tensor, recipe, per-panel boundary, native LME and source digest."""
from pathlib import Path
import os,sys,json,hashlib,csv
import numpy as np
from scipy.special import logsumexp
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parent
src=base/'MRTRACE_RCA'
sys.path.insert(0,str(src))
from app.experiment import roster,TRAINING,PUBLIC,sha,uid,csvout
from app.collect import packs
from app.plan import JOBS,bounds
E=roster()
LOCAL=Path(os.environ.get('RCA_LOCAL_ROOT',src/'local')).resolve()
CACHE=LOCAL/'cache'
if not __debug__: raise RuntimeError('Do not disable assertions')
N=[21384,449919,172801]
reference={a:[np.load(CACHE/a/(uid(e)+'.npz'))['block'] for e in E] for a in ('pair','polarity','pair_noATF','polarity_noATF')}
def verify(name):
    job=JOBS[name];err=[];drifts=[];same=equal=missing=0;win=0;oned=0;diffs=[]
    for ix,(e,d,z) in enumerate(packs(CACHE,job,E)):
        anchor,bs=bounds(e['start'],e['stop'],N[e['i']],job)
        assert int(d['anchor'])==anchor and np.array_equal(d['bounds'],bs)
        assert str(d['sha'])==TRAINING
        assert z.shape==(len(bs),3,len(e['candidates']),(bs[0][1]-bs[0][0]+7)//8)
        win+=len(bs)
        oned+=int(z.shape[-1]==1)
        ref='polarity' if job.transform.startswith('neg') else 'pair'
        if job.stage=='shift_atf':ref+='_noATF'
        if job.window!='base' and bs==bounds(e['start'],e['stop'],N[e['i']],JOBS[ref])[1]:
            block=reference[ref][ix]
            same+=1;equal+=int(np.array_equal(d['block'],block))
            diffs.append(float(np.max(abs(block.astype('d')-d['block']))))
        native=logsumexp(z[:,2],axis=-1)-np.log(z.shape[-1])
        gap=float(np.max(abs(native-d['native'])))
        drift=float(d['drift'])
        assert gap<=6e-6 and ((bool(job.check) and 0<=drift<=1e-5) or (not job.check and drift==-1))
        drifts.append(drift);err.append(gap)
    assert len(err)==75
    return [name,job.stage,len(err),win,oned,max(err),max(drifts),same,equal,max(diffs,default=None)]
if __name__=='__main__':
    env=json.loads((CACHE/'runtime.json').read_bytes())
    assert env['weight']==PUBLIC and not env['record_drift'] and not env['portable']
    weights=Path(os.environ.get('MR_TRACE_WEIGHTS',src/'weights/MR-TRACE-19k.pt'))
    if weights.exists() or 'MR_TRACE_WEIGHTS' in os.environ:
        assert sha(weights)==PUBLIC
        print('Verified weights on disk')
    else:
        print('Weight identity checked against cache receipt only, no checkpoint loaded')
    (base/'analysis').mkdir(exist_ok=True)
    h=hashlib.sha256()
    files=[*src.glob('app/*.py'),*src.glob('model/**/*.py'),src/'previous/single_pass.py']
    for f in sorted(files,key=lambda x:x.relative_to(src).parts):
        h.update(f.relative_to(src).as_posix().encode());h.update(f.read_bytes())
    assert h.hexdigest()==env['code']
    for g in ('locked','wide'):
        archive=LOCAL/'cpu'/g/'events.npz'
        if not archive.exists():
            print('Optional old CPU replay absent:',g)
            continue
        with np.load(src/'results'/g/'events.npz') as a,np.load(archive) as b:
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    assert len(list(CACHE.glob('*/*.npz')))==14775
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(verify,JOBS))
    csvout(base/'analysis/tensors.csv',['job','stage','packs','windows','single_patch','native_error','archive_error','same_window_as_pair','equal_block_same_window','max_delta_same_window'],rows)
    assert len(rows)==197 and sum(x[2] for x in rows)==14775
    p=LOCAL/'scores/pilot'
    from app.compare import comparisons
    found={f.parent.name for f in p.glob('*/events.npz')}
    assert found==set(JOBS)
    assert all(ref in found for j in JOBS for _,ref in comparisons(j))
    missing=p/'paired/missing_controls.csv'
    if missing.exists():
        with missing.open(encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==0
    for k in ['pair','polarity']:
        assert next(x for x in rows if x[0]==k+'_longPost')[8]==75
    print('PASS',len(rows),sum(x[2] for x in rows),sum(x[3] for x in rows),max(x[5] for x in rows),max(x[6] for x in rows))
