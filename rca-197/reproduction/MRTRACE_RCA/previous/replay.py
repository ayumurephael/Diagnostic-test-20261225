"""MR-TRACE 19k, single-input experiments. Only model logits enter ranking.
python replay.py /path/to/Exp_RCA_20261219 --out runs
Optionally add --extended /path/to/extra (use run.py export).
"""
import hashlib, zipfile, json, io, csv, argparse
from pathlib import Path
import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import rankdata
SOURCE=('MSDS','SWaT','WADI.A2')
METRIC=('MRR','Hit@1','Recall@3')
ARCHIVE='0a8c640f08fca9cb56df2ef5cdd57a02082c8dfb6c22d3e8bffd6bdf6caa32fc'
CKPT='6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9'
VIEWS=('base','pair','after','history','local','polarity')
EPS=1e-12
# Results use the checkpoint's native LME (beta=1) whenever available.
def pool(z,mode):
    # W x 3 x C x P -> 3 x C. Reduce each model window separately, then max across windows.
    if mode=='max':return z.max(axis=(0,3))
    if mode=='mean':return z.mean(-1).max(0)
    if mode.startswith('top'):
        k=min(int(mode[3:]),z.shape[-1])
        return np.partition(z,-k,axis=-1)[...,-k:].mean(-1).max(0)
    beta={'lme':1,'hot2':2,'hot4':4,'hot8':8}[mode]
    return ((logsumexp(z*beta,axis=-1)-np.log(z.shape[-1]))/beta).max(0)

def confidence(x):
    # x: rounds x candidates. A within-event, shift/scale-invariant lead.
    two=np.partition(x,-2,axis=1)[:,-2:]
    gap=two[:,1]-two[:,0]
    return gap/(gap+x.std(1)+EPS)
def schedules(x):
    # Closed forms of the three EMA recurrences. Weights in chronological order.
    w={'avg':(1,1,1)}
    for q in (0.25,0.5,2/3,0.75,0.9,1.5,2):
        w['geo'+('2d3' if q==2/3 else str(q))]=(1,q,q*q)
    for a in (0.5,0.6,0.7,0.8,0.9):
        # reverse: m3=x3, m2=a*x2+(1-a)*m3, m1=a*x1+(1-a)*m2
        w['rev'+str(a)]=(a,(1-a)*a,(1-a)**2)
    for a in (0.1,0.2,0.3,0.5):
        w['fwd'+str(a)]=((1-a)**2,(1-a)*a,a)
    g=confidence(x)
    w['adaptive']=(1+g)*np.array([4,2,1]) # per-event, strictly early-biased if gaps are finite
    a,b=0.5+0.25*g[:2]
    w['dynRev']=(a,(1-a)*b,(1-a)*(1-b))
    w['dynFlat']=1+g
    # Agreement: let the two later rounds correct a low-confidence first choice.
    agree=x[1].argmax()==x[2].argmax() and (x[1:]==x[1:].max(1,keepdims=True)).sum()==2
    w['agree']=(1,1,1) if agree else (4,2,1)
    return {k:np.asarray(v,dtype=float)/sum(v) for k,v in w.items()}

def transform(x,space):
    if space=='logit':return x
    if space=='prob':return expit(x)
    if space=='std':return (x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+EPS)
    r=rankdata(-x,method='average',axis=1)
    if space=='rank':return -r
    if space=='logrank':return -np.log((r-.5)/x.shape[1])
    raise KeyError(space)

MAIN=('avg','geo0.5','rev0.5','rev0.7','adaptive','dynRev','dynFlat','agree')
def rounds(x,full):
    for i in [3,1,2]:yield 'r'+str(i),x[i-1]
    w=schedules(x)
    for space in (('logit','prob','std','rank','logrank') if full else ('logit',)):
        y=transform(x,space)
        for k in (w if full and space=='logit' else MAIN):
            yield ('' if space=='logit' else space+'-')+k,(w[k][:,None]*y).sum(0)

def spare(x):
    # Continuous early-biased decay, shorter memory when round one has a clearer lead.
    q=0.25+0.5*(1-confidence(x)[0])
    w=np.array([1,q,q*q]);w/=w.sum()
    return w

def followup(view,z,offset):
    # A second, explicitly exploratory sweep, without selecting any algorithm by dataset.
    main=view in ('base','pair') or view.startswith('bypass')
    clean=view not in ('polarity',)
    pair=view!='base' and view!='bypass_base'
    if not main and clean:return
    y=pool(z,'max')
    ws=schedules(y)
    ws['decay']=spare(y)
    for k in ('decay','rev0.6','rev0.8','geo2d3','geo0.9','fwd0.2','fwd0.5'):
        mix=(z*ws[k][None,:,None,None]).sum(1,keepdims=True)
        yield f'{view}/max/pre-{k}',pool(mix,'max')[0]
    yield f'{view}/max/decay',(y*ws['decay'][:,None]).sum(0)
    # Vary the strength of cross-channel competition without using any historical statistics.
    # Multiplying every entry by the same positive constant does not affect rankings.
    if pair:
        a=int(offset)//8
        areas=[('all',0,None),('post',a,None),('near2',max(0,a-2),a+2),
               ('near4',max(0,a-4),a+4),('near8',max(0,a-8),a+8),('start4',a,a+4)]
    else:
        areas=[('all',0,None)]
    for inv in (0,0.25,0.5,1,2,4):
        rel=z-z.mean(2,keepdims=True) if inv==0 else z-logsumexp(z*inv,axis=2,keepdims=True)/inv
        if inv==0:label='center'
        else:label='rel'+str(inv)
        for area,lo,hi in areas:
            if area=='all' and inv==1:continue
            if area not in ('all','post','near4') and inv not in (0,1):continue
            for mode in (('max','top2') if area in ('all','post','near4') else ('max',)):
                x=pool(rel[...,lo:hi],mode)
                for key,val in rounds(x,False):
                    yield f'{view}/{area}.{label}-{mode}/{key}',val
    if not pair:return
    for area,lo,hi in areas:
        x=z[...,lo:hi]
        top=pool(x,'max');w=schedules(top);w['decay']=spare(top)
        for k in ('r1','r2','r3','avg','geo0.25','geo0.5','rev0.7','dynRev','adaptive','decay'):
            if k.startswith('r') and len(k)==2:mix=x[:,int(k[-1])-1:int(k[-1])]
            else:mix=(x*w[k][None,:,None,None]).sum(1,keepdims=True)
            if area=='all' and k.startswith('r') and len(k)==2:continue
            for mode in ('max','top2'):
                if mode=='max' and area=='all' and (main or k in ('geo0.5','adaptive')):continue
                if len(k)==2 and mode=='max' and area!='near8':continue
                name=k if len(k)==2 else 'pre-'+k
                yield f'{view}/{area}.plain-{mode}/{name}',pool(mix,mode)[0]
    # Keep a single onset-centered output interval, use only the model's third round LME.
    for l in (1,2,4,8):
        for r in (1,2,4,8):
            if l==r and l<=4:continue
            for mode in ('lme','max'):
                block=z[...,max(0,a-l):a+r]
                for d in [1,2,3]:
                    yield f'{view}/left{l}right{r}-{mode}/r{d}',pool(block,mode)[d-1]

def robustness(view,z,offset):
    # Final grid. Tests duration, competition and depth jointly around the second sweep.
    if view not in ('pair','polarity','bypass_pair','bypass_polarity'):return
    a=int(offset)//8
    # Matched ablations for the final reverse EMA. No search over additional coefficients.
    if view.endswith('polarity'):
        x=pool(z,'max')
        yield f'{view}/max/rev0.6',(schedules(x)['rev0.6'][:,None]*x).sum(0)
    x=pool(z[...,max(0,a-4):a+8],'max')
    yield f'{view}/left4right8-max/rev0.6',(schedules(x)['rev0.6'][:,None]*x).sum(0)
    for inv in (0.5,1,2,4,8):
        rel=z-logsumexp(inv*z,axis=2,keepdims=True)/inv
        for l,r in ((0,0),(2,2),(4,4),(8,8),(2,4),(4,8),(4,2),(8,4)):
            if l:
                area=f'near{l}' if l==r else f'left{l}right{r}'
                sub=rel[...,max(0,a-l):a+r]
            else:
                area='all';sub=rel
            mode=f'{area}.rel{inv}-max' if (area,inv)!=('all',1) else 'relative-max'
            x=pool(sub,'max')
            exists=(inv!=8 and area in ('all','near4')) or (inv==1 and area in ('near2','near8'))
            if not exists:
                for k,val in rounds(x,False):yield f'{view}/{mode}/{k}',val
            w=schedules(x);w['decay']=spare(x)
            for k in ('geo0.25','geo0.75','rev0.6','rev0.8','rev0.9','decay'):
                yield f'{view}/{mode}/{k}',(w[k][:,None]*x).sum(0)
            for k in ('geo0.25','geo0.5','rev0.7','dynRev','adaptive','avg'):
                val=(w[k][None,:,None,None]*sub).sum(1,keepdims=True)
                yield f'{view}/{mode}/pre-{k}',pool(val,'max')[0]

def test_view(view,d,offset):
    # Full-ATF vs new, separately captured noATF blocks share the same readout code.
    ext=view.startswith('bypass')
    kind=view.split('_')[-1]
    z=d['block'][:,1:4].astype(np.float64)
    assert np.isfinite(z).all() and z.shape[1]==3
    native=np.stack([d[k].astype(float).max(0) for k in ('r1','r2','native')])
    np.testing.assert_allclose(pool(z,'lme'),native,rtol=0,atol=6e-6)
    main=kind in ('base','pair')
    for mode in ('lme','max','top2','top4','top8','hot2','hot4','hot8','mean'):
        if not main and mode not in ('lme','max','top2','top4','hot4','mean'):continue
        x=native if mode=='lme' else pool(z,mode)
        for key,val in rounds(x,main and mode in ('max','lme')):
            yield f'{view}/{mode}/{key}',val
        # Fuse matching patch logits first. No alignment across distinct windows.
        if mode in ('max','lme'):
            w=schedules(x)
            for k in (('avg','geo0.5','geo0.25','geo0.75','rev0.5','rev0.7','rev0.9','adaptive','dynRev') if main else ('geo0.5','adaptive')):
                fused=(w[k][None,:,None,None]*z).sum(1,keepdims=True)
                yield f'{view}/{mode}/pre-{k}',pool(fused,mode)[0]
    if main or kind in ('local','polarity','history'):
        relative=z-logsumexp(z,axis=2,keepdims=True)
        for mode in ('lme','max','top2','top4'):
            for key,val in rounds(pool(relative,mode),False):
                yield f'{view}/relative-{mode}/{key}',val
    if kind in ('pair','local','polarity','history'):
        # A patch can straddle the boundary. Include it as the first post-onset block.
        a=int(offset)//8
        assert z.shape[0]==1 and 0<=a<z.shape[-1]
        for name,lo,hi in [('post',a,None),('near1',max(0,a-1),a+1),
                            ('near2',max(0,a-2),a+2),('near4',max(0,a-4),a+4),
                            ('start1',a,a+1),('start2',a,a+2),('start4',a,a+4),('start8',a,a+8)]:
            zz=z[...,lo:hi]
            for mode in (('max',) if name=='start1' else ('lme','max')):
                for key,val in rounds(pool(zz,mode),False):
                    yield f'{view}/{name}-{mode}/{key}',val
    yield from followup(view,z,offset)
    yield from robustness(view,z,offset)
    if not ext and main:
        for term in ('noATF','fineQ','fineKV','noRelation','noCarry','uniform','noCompetition','noGRU'):
            yield f'{view}/lme/{term}',d[term].astype(float).max(0)

def load_pack(z,name):
    with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as f:
        assert str(f['sha'])==CKPT
        return dict(f)

def event_vectors(views,anchor):
    # Precomputed for speed. Each alternative below needs one input kind only.
    out={}
    for view,d in views.items():
        for key,val in test_view(view,d,anchor-d['bounds'][0,0]):
            assert key not in out,key
            out[key]=val
    # View "pair" only. Before inference enable/disable ATF for a whole window by its patch count.
    # p<=8 or p<=32 means the medium/coarse branch respectively has only one patch.
    n=views['pair']['block'].shape[-1]
    for threshold in (8,32):
        for flag in ('long','short'):
            bypass=(n>threshold) if flag=='long' else (n<=threshold)
            for mode in ('lme','max','top2','top4'):
                for k in ('r1','r3','avg','geo0.5','rev0.7','adaptive'):
                    out[f'gate{flag}{threshold}/{mode}/{k}']=out['pair/lme/noATF'] if bypass else out[f'pair/{mode}/{k}']
    return out

def truth(e):
    names=e['candidates']
    ids=[hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in names]
    return np.isin(names,e['targets']),np.argsort(ids)
def assess(v,y,tie_order):
    # Exact tie-breaking, in the order defined by src/evaluate.py.
    order=tie_order[np.argsort(-v[:,tie_order],axis=1,kind='stable')]
    hits=y[order]
    pos=hits.argmax(1)+1
    score=np.stack((1/pos,pos==1,hits[:,:3].sum(1)/y.sum()),axis=-1)
    ties=(v==v.max(1,keepdims=True)).sum(1)
    return score,order[:,:3],pos,ties

def main(root,out,extended=None):
    root=Path(root);out=Path(out);out.mkdir(exist_ok=True,parents=True)
    raw=root/'results'/'records.zip'
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==ARCHIVE
    with zipfile.ZipFile(raw) as z:
        records=[r for r in json.loads(z.read('meta.json')) if r['i']<3]
        assert [sum(r['i']==i for r in records) for i in range(3)]==[29,35,11]
        ar=json.loads((root/'results'/'full_events.json').read_bytes())
        ref={(e['i'],e['j']):e for e in ar}
        scores=[];winners=[];ranks=[];ties=[];seen=[];checks=0
        for ix,e in enumerate(records):
            i,j=e['i'],e['j'];pre=f'{i}-{j:03d}-'
            views={k:load_pack(z,pre+k+'.npz') for k in VIEWS}
            if extended:
                for v in ('base','pair','polarity'):
                    if v=='polarity' and not (Path(extended)/'0-000-polarity.npz').exists():continue
                    with np.load(Path(extended)/(pre+v+'.npz'),allow_pickle=False) as f:
                        d=dict(f)
                    assert str(d['sha'])==CKPT
                    np.testing.assert_array_equal(d['bounds'],views[v]['bounds'])
                    if v!='polarity':np.testing.assert_allclose(d['native'],views[v]['noATF'],rtol=0,atol=1e-5)
                    views['bypass_'+v]=d
            h=min(e['start'],256,e['stop']-e['start'])
            assert views['pair']['bounds'].tolist()==[[e['start']-h,e['start']+h]]
            outv=event_vectors(views,e['start'])
            if ix==0:names=list(outv)
            assert names==list(outv)
            v=np.stack(list(outv.values()))
            assert np.isfinite(v).all()
            m,top,pos,t=assess(v,*truth(e))
            for u,k in [('base/lme/r3','native'),('base/lme/r1','r1'),('base/lme/r2','r2'),('base/max/r3','peak'),
                        ('pair/lme/r3','pair'),('pair/lme/r1','pair_r1'),('pair/lme/r2','pair_r2'),
                        ('base/lme/noATF','noATF'),('pair/lme/noATF','pair_noATF'),('pair/lme/noRelation','pair_noRelation'),
                        ('base/lme/noRelation','noRelation'),('polarity/lme/r3','polarity'),('local/lme/r3','local'),
                        ('history/lme/r3','history'),('after/lme/r3','after')]:
                b=names.index(u);r=ref[i,j]
                assert top[b,0]==r['top'][k] and pos[b]==r['ranks'][k],(e['event'],u,pos[b],r['ranks'][k])
                np.testing.assert_array_equal(m[b],r['scores'][k])
                checks+=1
            scores.append(m);winners.append(top);ranks.append(pos);ties.append(t)
            seen.append([i,j,e['event'],e['stop']-e['start'],h,len(e['targets']),views['pair']['block'].shape[-1]])
            if (ix+1)%15==0:print(ix+1,'events',len(names),'settings',flush=True)
        np.savez_compressed(out/'events.npz',scores=np.array(scores),top=np.array(winners,dtype=np.int16),
            pos=np.array(ranks,dtype=np.int16),ties=np.array(ties,dtype=np.int16),names=np.array(names),cases=np.array(seen))
        print('Verified',checks,'event × control matches.')
        compact=[{k:e[k] for k in ('candidates','i','j','event','start','stop','targets')} for e in records]
        (out/'cases.json').write_text(json.dumps(compact,ensure_ascii=False),encoding='utf8')
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('repo',type=Path);p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--extended',type=Path)
    a=p.parse_args();main(a.repo,a.out,a.extended)
