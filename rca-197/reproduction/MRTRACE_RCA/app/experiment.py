"""Shared CPU evaluation and model-output cache evaluator. Absolute paths are unnecessary."""
from pathlib import Path
import csv,io,hashlib,json,zipfile
import numpy as np
from .readout import CAL,SHORT,WEIGHTS,calibrate,temporal,crop,weights
ROOT=Path(__file__).resolve().parents[1]
RECORD=ROOT/'archive/results/records.zip'
SOURCES=('MSDS','SWaT','WADI.A2')
MET=('MRR','Hit@1','Recall@3')
ARCHIVE_SHA='0a8c640f08fca9cb56df2ef5cdd57a02082c8dfb6c22d3e8bffd6bdf6caa32fc'
TRAINING='6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9'
PUBLIC='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
def sha(path):
    with Path(path).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def csvout(path,headers,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)
def roster():
    if sha(RECORD)!=ARCHIVE_SHA:raise ValueError('Wrong records.zip')
    with zipfile.ZipFile(RECORD) as z:rows=[r for r in json.loads(z.read('meta.json')) if r['i']<3]
    assert [(r['i'],r['j']) for r in rows]==[(i,j) for i,n in enumerate((29,35,11)) for j in range(n)]
    return rows
def uid(r):return "%d-%03d"%(r['i'],r['j'])
def read(z,r,v):
    with np.load(io.BytesIO(z.read(uid(r)+'-'+v+'.npz')),allow_pickle=False) as f:
        assert str(f['sha'])==TRAINING
        return {k:f[k] for k in f if k in ('block','bounds','native','noATF','fineQ','fineKV','noRelation','noTemporal','noCarry','noGRU','noLag','uniform','noMessage','noCompetition','fixedRead','noFF')}
def getz(d):
    z=np.asarray(d['block'][:,1:4],dtype=np.float64)
    if not np.isfinite(z).all() or z.shape[1]!=3:raise ValueError('Incomplete or non-finite patch logits')
    return z
def grid(kind,multi=False):
    focus=['4x8','full'] if not multi else ['full']
    if kind=='locked':return [(r,m,'max','ema60') for r in focus for m in CAL]
    if kind=='pilot':return [(r,m,'max',k) for r in focus for m in ['raw','lse4','mean','top2','second','loo'] for k in ['r1','r2','r3','avg','ema60','geo16']]
    if kind=='confirm':return [(r,m,'max',k) for r in focus for m in ['raw','lse4','top2','second'] for k in ('r1','avg','ema60')]
    if kind=='wide':
        regions=['full'] if multi else ['full','post','0x4','1x2','2x4','2x8','4x4','4x8','8x4','8x8','8x16']
        return [(r,m,p,k) for r in regions for m in SHORT for p in ('max','top2','run2','lme1')
                for k in ('r1','r2','r3','avg','ema60','ema70','geo16','adaptive','dynamic','pregeo16')]
    if kind=='deep':
        regions=['full'] if multi else ['full','post','0x2','1x1','1x4','2x2','2x4','2x8','4x2','4x4','4x8','4x12','4x16','8x4','8x8','8x16']
        return [(r,m,p,k) for r in regions for m in CAL for p in ('max','mean','top2','top3','run2','run4','lme1','lme4')
                for k in [*WEIGHTS,'adaptive','dynamic','pregeo16','preema60']]
    raise KeyError(kind)
def vectors(z,h,spec):
    """No labels or source passed. Grid sorted by region, calibrator, time pooling."""
    r0=m0=p0=None;ans=[]
    for r,m,p,k in spec:
        if r!=r0:x=crop(z,h,r);r0=r;m0=None
        if m!=m0:u=calibrate(x,m);m0=m;p0=None
        if p!=p0:q=temporal(u,p);p0=p
        if k.startswith('pre'):
            w=weights(None,k[3:])
            v=temporal((u*w[None,:,None,None]).sum(1,keepdims=True),p)[0]
        elif k in ('r1','r2','r3'):v=q[int(k[1])-1]
        else:v=(weights(q,k)[:,None]*q).sum(0)
        ans.append(v)
    ans=np.stack(ans)
    if not np.isfinite(ans).all():raise ArithmeticError('nonfinite score')
    return ans
def evaluate(v,e):
    y=np.isin(e['candidates'],e['targets']); assert y.any() and y.sum()==len(e['targets'])
    ids=[hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in e['candidates']]
    tie=np.argsort(ids)
    order=tie[np.argsort(-v[:,tie],kind='stable',axis=1)]
    hits=y[order];rank=hits.argmax(1)+1
    m=100*np.stack((1/rank,rank==1,hits[:,:3].sum(1)/y.sum()),-1)
    t=v==v.max(1,keepdims=True)
    expected=(t&y).sum(1)/t.sum(1)*100
    return m,order[:,:3].astype('i2'),rank.astype('i2'),t.sum(1).astype('i2'),expected
def aggregate(m):
    g=np.stack([t.mean(0) for t in np.split(m,[29,64])],axis=1)
    return g,g.mean(1)
def paired(x,seed=17,reps=10000):
    rng=np.random.default_rng(seed);boot=[]
    for a in np.split(x,[29,64]):
        choices=rng.integers(len(a),size=(reps,len(a)))
        boot.append(a[choices].mean(1))
    return np.quantile(np.mean(boot,0),[.025,.975],axis=0)
def analyse(folder,events,keys,ev,kind):
    folder.mkdir(parents=True,exist_ok=True)
    m,top,pos,ties,eh=[np.stack(v) for v in zip(*ev)]
    assert len(m)==75 and len(set(keys))==len(keys)
    g,a=aggregate(m);gt,at=aggregate(eh)
    archive=np.load(ROOT/'previous/runs/events.npz',allow_pickle=False)
    n=archive['names'].tolist();prior=archive['scores']*100
    base=prior[:,n.index('base/lme/r3')];old=prior[:,n.index('polarity/left4right8.rel4-max/rev0.6')]
    gb,ab=aggregate(base[:,None]);go,ao=aggregate(old[:,None])
    assert all(e['event']==w[2] for e,w in zip(events,archive['cases'],strict=True))
    comp=['_'.join([s,k]) for s in SOURCES for k in MET]
    export=[]
    for j,method in enumerate(keys):
        diff=g[j]-gb[0]
        export.append([method,*a[j],a[j].mean(),*g[j].flat,*(a[j]-ao[0]),*(a[j]-ab[0]),int((ties[:,j]>1).sum()),at[j],
                       int((pos[:,j]==1).sum()),int((diff>1e-8).all()),diff.min(),int((m[:,j,0]>old[:,0]).sum()),int((m[:,j,0]<old[:,0]).sum())])
    cols=['id',*MET,'mean3',*comp,*['delta_old_'+k for k in MET],*['delta_native_'+k for k in MET],'first_ties','expected_hit_random_tie','hits_of_75','all9_up_vs_native','min_gain_vs_native','wins_rank_vs_old','losses_rank_vs_old']
    csvout(folder/'grid.csv',cols,export)
    np.savez_compressed(folder/'events.npz',keys=np.array(keys),events=np.array([uid(r) for r in events]),
        scores=m,top=top,rank=pos,ties=ties,expected_hit_random_tie=eh)
    # Pick using the other two sources only. Never use source to score the candidate vectors.
    folds=[];outs=[];picks=set()
    for i in range(3):
        j=int(np.argmax(np.delete(g,i,axis=1).mean((1,2))))
        folds.append([SOURCES[i],keys[j],*g[j,i]]);outs.append(g[j,i]);picks.add(j)
    folds.append(['macro','three choices',*np.mean(outs,0)])
    csvout(folder/'holdout.csv',['source','picked_rule',*MET],folds)
    picks.update(int(x) for x in [*np.argmax(a,axis=0),a.mean(1).argmax()])
    if kind=='locked':
        picks.update(j for j,k in enumerate(keys) if k.startswith('polarity/4x8/'))
        focus=keys.index('polarity/4x8/lse4/max/ema60')
        assert np.allclose(m[:,focus],old,atol=1e-12,rtol=0)
        assert np.array_equal(top[:,focus],archive['top'][:,n.index('polarity/left4right8.rel4-max/rev0.6')])
        for key,ref in [('polarity/4x8/raw/max/ema60','polarity/left4right8-max/rev0.6'),('pair/full/raw/max/ema60','pair/max/rev0.6'),('pair/4x8/lse4/max/ema60','pair/left4right8.rel4-max/rev0.6'),('pair/full/lse4/max/ema60','pair/all.rel4-max/rev0.6')]:
            assert np.array_equal(top[:,keys.index(key)],archive['top'][:,n.index(ref)])
    intervals=[];details=[]
    for j in sorted(picks):
        ci=paired(m[:,j]-old)
        intervals.append([keys[j],*(a[j]-ao[0]),*ci.flat,*[int(((m[:,j,k]-old[:,k])*sgn>0).sum()) for k in range(3) for sgn in [1,-1]]])
        for x,e in enumerate(events):
            details.append([keys[j],SOURCES[e['i']],e['event'],'|'.join(e['targets']),pos[x,j],*[e['candidates'][l] for l in top[x,j]],*m[x,j],ties[x,j],eh[x,j]])
    csvout(folder/'intervals.csv',['id',*MET,*['lo_'+k for k in MET],*['hi_'+k for k in MET],*[k+flag for k in MET for flag in ('_win','_loss')]],intervals)
    csvout(folder/'examples.csv',['id','source','event','truth','first_rank','first','second','third',*MET,'ties','expected_hit_random_tie'],details)
    print(folder.name,len(keys),'rules;',len(keys)*len(events),'event evaluations. Leader by mean',keys[a.mean(1).argmax()],a[a.mean(1).argmax()].round(3),flush=True)
def run_archive(folder,kind='locked',views=('polarity','pair')):
    events=roster();results=[];examples=[]
    spec=grid(kind);keys=[v+'/'+('/'.join(rule)) for v in views for rule in spec]
    with zipfile.ZipFile(RECORD) as archive:
        for ix,e in enumerate(events):
            scores=[]
            for v in views:
                d=read(archive,e,v);z=getz(d)
                off=int(e['start']-d['bounds'][0,0])
                assert z.shape[0]==1 and z.shape[2]==len(e['candidates'])
                val=vectors(z,off,spec)
                scores.append(val)
                if kind=='locked' and v=='polarity':
                    for j,c in enumerate(e['candidates']):
                        examples.append([SOURCES[e['i']],e['event'],c,int(c in e['targets']),*[val[spec.index(('4x8',m,'max','ema60')),j] for m in CAL]])
            results.append(evaluate(np.concatenate(scores),e))
            if ix%15==14:print('processed',ix+1,flush=True)
    analyse(folder,events,keys,results,kind)
    if examples:csvout(folder/'candidate_scores.csv',['source','event','channel','target',*CAL],examples)
