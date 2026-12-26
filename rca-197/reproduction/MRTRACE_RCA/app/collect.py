"""Private benchmark replay. Inputs stay local. A cache contains only derived scores."""
import os,sys,json,zipfile,tempfile,hashlib
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from .experiment import ROOT,sha,TRAINING,PUBLIC,roster,RECORD,uid,read,getz
from .plan import bounds
PANELS=('msds-direct-service-logs','swat-thuml','wadi-a2')
def codehash():
    h=hashlib.sha256()
    for f in sorted([*ROOT.glob('app/*.py'),*ROOT.glob('model/**/*.py'),ROOT/'previous/single_pass.py']):
        h.update(str(f.relative_to(ROOT)).encode());h.update(f.read_bytes())
    return h.hexdigest()
def sources(path,portable):
    if portable:
        for name in PANELS:
            p=path/(name+'.npz')
            if not p.is_file():raise FileNotFoundError(p)
            yield p
    else:
        sys.path.insert(0,str(ROOT/'archive/gpu'))
        os.environ.setdefault('RCA_REPLAY_DIR',str(ROOT/'local/scratch'))
        os.environ['RCA_DATA']=str(path)
        os.environ.setdefault('MR_TRACE_WEIGHTS',str(ROOT/'weights/MR-TRACE-19k.pt'))
        from params import PANELS as protocols
        for panel,_,checksum in protocols[:3]:
            meta=path/'protocols/real'/(panel+'.json')
            if sha(meta)!=checksum:raise ValueError('Unmatched protocol '+panel+'. For a separate prepared copy see --portable.')
            record,=json.loads(meta.read_bytes())
            p=path/'data/benchmarks'/record['file']
            if sha(p)!=record['sha256']:raise ValueError('Observation digest mismatch '+panel)
            yield p
def inputs(p,events):
    with np.load(p,allow_pickle=False) as f:
        x=f['x'];t=f['time'];ref=f['reference']
        names=f['columns'].astype(str).tolist()
    if not (x.ndim==2 and t.shape==(len(x),) and x.shape[1]==len(names) and ref.ndim==2 and ref.shape[1]==len(names)):
        raise ValueError('Bad data shapes in '+p.name)
    if not all(e['candidates']==names and 0<e['start']<e['stop']<=len(x) for e in events):
        raise ValueError('Event or candidate mismatch '+p.name)
    return x,t,ref
def save(path,**data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        np.savez_compressed(f,**data)
    os.replace(f.name,path)
def run_one(p,j,x,t,ref,a,b):
    import torch
    from shifted_attention.evaluation.inference import normalizer
    from .intervene import variant
    anchor,bs=bounds(a,b,len(x),j)
    window=int(j.ref[5:]) if j.ref.startswith('local') else 512
    center,scale=normalizer(ref if j.ref=='default' and len(ref) else x[max(0,anchor-window):anchor])
    trans=j.transform;channels=x.shape[1];perm=np.arange(channels);sign=-1 if trans.startswith('neg') else 1
    if 'perm' in trans:perm=np.random.default_rng(int(trans.split('perm')[1])).permutation(channels)
    if trans.startswith('rand'):sign=np.random.default_rng(int(trans[4:])).choice([-1,1],channels).astype('f')
    blocks=[];logits=[]
    with torch.inference_mode():
        for u,v in bs:
            y=x[u:v];time=t[u:v];stats=(center*sign,scale)
            y=y*sign
            if j.scale!=1 or j.clip!=30:
                y=np.clip((y-center*sign)/scale*j.scale,-j.clip,j.clip)
                stats=(np.zeros_like(center),np.ones_like(scale))
            if 'time' in trans:y=y[np.random.default_rng(int(trans.split('time')[1])).permutation(len(y))]
            if 'perm' in trans:
                y=y[:,perm];stats=tuple(z[perm] for z in stats)
            with variant(p.model,j.change) as buf:
                pred=p.window(y,time,stats,tasks='rca')
            if not pred['root_valid'].all() or len(buf)!=1:raise ValueError('Invalid support or wrong window count')
            idx=np.argsort(perm);blocks.append(buf[0][:,idx,:]);logits.append(pred['root_logits'][idx])
    zs=np.stack(blocks);lo=np.stack(logits);lm=logsumexp(zs.astype('d'),axis=-1)-np.log(zs.shape[-1])
    if not np.isfinite(zs).all():raise ValueError('Missing patch scores')
    np.testing.assert_allclose(lm[:,3],lo,atol=6e-6,rtol=0)
    return dict(sha=TRAINING,block=zs,native=lo,r1=lm[:,1],r2=lm[:,2],bounds=np.asarray(bs),anchor=anchor)
def cachejob(p,j,x,t,ref,e,z,dest,receipt,strict):
    filename=dest/j.name/(uid(e)+'.npz')
    recipe=json.dumps(j.export(),sort_keys=True,ensure_ascii=False)
    if filename.exists():
        with np.load(filename,allow_pickle=False) as f:
            if str(f['signature'])!=receipt or str(f['recipe'])!=recipe:raise RuntimeError('Cached inputs differ. Choose a new --out directory.')
            if strict and float(f['drift'])>1e-5:raise AssertionError('Archived score drift in '+str(filename))
        return
    d=run_one(p,j,x,t,ref,e['start'],e['stop']);err=-1.
    if j.check:
        v,k=j.check.split(':');base=read(z,e,v)
        np.testing.assert_array_equal(d['bounds'],base['bounds'])
        err=float(np.max(abs(d['native'].astype(float)-base[k])))
        if k=='native':err=max(err,float(np.max(abs(d['block'].astype(float)-base['block']))))
        if strict and err>1e-5:raise AssertionError(f'{j.name}/{uid(e)} archive drift {err}; check environment or use --record-drift for a separately labelled run')
    save(filename,**d,drift=err,signature=receipt,recipe=recipe)
def collect(jobs,dest,device,path,weights,portable=False,record_drift=False):
    import torch
    from shifted_attention.evaluation.inference import Predictor
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Set --device cpu for a separate CPU experiment.')
    torch.backends.cuda.matmul.allow_tf32=False
    checksum=sha(weights)
    if checksum not in (TRAINING,PUBLIC):raise ValueError('Unexpected model package')
    files=list(sources(path,portable));events=roster()
    info=dict(files=[sha(f) for f in files],portable=portable,weight=checksum,code=codehash(),torch=str(torch.__version__),numpy=np.__version__,
              device=device,gpu=torch.cuda.get_device_name(device) if device.startswith('cuda') else None,record_drift=record_drift)
    blob=json.dumps(info,sort_keys=True).encode()
    sig=hashlib.sha256(blob).hexdigest()
    dest.mkdir(parents=True,exist_ok=True);stamp=dest/'runtime.json'
    if stamp.exists() and stamp.read_bytes()!=blob:raise ValueError('Cache environment changed. Select another output directory.')
    if not stamp.exists():stamp.write_bytes(blob)
    p=Predictor(weights,device)
    with zipfile.ZipFile(RECORD) as z:
        for i,file in enumerate(files):
            panel=[e for e in events if e['i']==i]
            x,t,ref=inputs(file,panel)
            for j in jobs:
                for e in panel:cachejob(p,j,x,t,ref,e,z,dest,sig,not record_drift)
                print('cached',PANELS[i],j.name,len(panel),flush=True)
            del x,t,ref
def packs(cache,j,events):
    receipt=hashlib.sha256((cache/'runtime.json').read_bytes()).hexdigest()
    recipe=json.dumps(j.export(),sort_keys=True,ensure_ascii=False)
    for e in events:
        file=cache/j.name/(uid(e)+'.npz')
        with np.load(file,allow_pickle=False) as f:
            if str(f['signature'])!=receipt or str(f['recipe'])!=recipe:raise ValueError('Cache mismatch '+str(file))
            d=dict(f)
        z=getz(d)
        if z.shape[2]!=len(e['candidates']):raise ValueError('Wrong channel count')
        yield e,d,z
def score_cache(jobs,cache,out,kind):
    from .experiment import evaluate,analyse,vectors,grid,csvout
    events=roster();summary=[];drifts=[]
    import csv
    for j in jobs:
        spec=grid(kind,multi=j.window in ('base','pastOnly'))
        keys=['/'.join([j.name,*r]) for r in spec]
        results=[];drift=[]
        for e,d,z in packs(cache,j,events):
            off=int(d['anchor']-d['bounds'][0,0])
            v=vectors(z,off,spec)
            results.append(evaluate(v,e))
            drift.append(float(d['drift']))
        directory=out/j.name
        analyse(directory,events,keys,results,kind if kind!='locked' else 'local-locked')
        with (directory/'grid.csv').open(encoding='utf-8-sig') as f:
            reader=csv.reader(f);header=next(reader);summary.extend(reader)
        drifts.append([j.name,j.check or 'no matching upstream arm',len(drift),max(drift)])
    # Keep one manifest per command, so staged runs never overwrite another stage's combined table.
    suffix=hashlib.sha256(','.join(j.name for j in jobs).encode()).hexdigest()[:10]
    csvout(out/('combined-'+suffix+'.csv'),header,summary)
    csvout(out/('drift-'+suffix+'.csv'),['job','reference','n','max_abs_error_or_neg1'],drifts)
    (out/'runtime.json').write_bytes((cache/'runtime.json').read_bytes())
def export_old(cache,out):
    from .plan import JOBS
    events=roster()
    for v in ('base','pair','polarity'):
        for e,d,z in packs(cache,JOBS[v+'_noATF'],events):save(out/(uid(e)+'-'+v+'.npz'),**d)
