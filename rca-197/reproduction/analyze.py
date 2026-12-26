"""Protocol-preserving comparisons and nested diagnostics. Run after the handoff scoring scripts."""
from pathlib import Path
import os,sys,json,csv,itertools
import numpy as np
BASE=Path(__file__).resolve().parent
src=BASE/'MRTRACE_RCA'
sys.path.insert(0,str(src))
from app.experiment import roster,uid,aggregate,paired,grid,read,getz,vectors,evaluate,MET,SOURCES,csvout
from app.plan import JOBS,bounds
LOCAL=Path(os.environ.get('RCA_LOCAL_ROOT',src/'local')).resolve()
P=LOCAL/'scores'
O=BASE/'analysis'
O.mkdir(exist_ok=True)
E=roster()
G=np.array([e['i'] for e in E])
MAIN=['pair','pair_noATF','polarity','polarity_noATF']
A='4x8/lse4/max/ema60'
B='4x8/second/max/avg'
def fmt(x):return np.round(x,5).tolist()
def avg(x):return np.array([x[G==i].mean(0) for i in range(3)])
def write(name,rows):
    (O/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf-8')
def table(name,rows):
    rows=list(rows)
    csvout(O/(name+'.csv'),list(rows[0]),[list(d.values()) for d in rows])
def fetch(arm,kind='pilot'):
    with np.load(P/kind/arm/'events.npz') as f:
        assert f['events'].tolist()==[uid(e) for e in E]
        keys=f['keys'].tolist(); assert len(keys)==len(grid(kind,JOBS[arm].window in ('base','pastOnly')))
        assert keys==[arm+'/'+'/'.join(k) for k in grid(kind,JOBS[arm].window in ('base','pastOnly'))]
        assert f['scores'].shape==(75,len(keys),3)
        return {k:f[k] for k in f.files}
def verify(f):
    rank=f['rank'];top=f['top'];m=f['scores']
    for i,e in enumerate(E):
        y=np.isin(e['candidates'],e['targets'])
        assert top[i].min()>=0 and top[i].max()<len(y)
        assert np.all(np.diff(np.sort(top[i],1),axis=1)>0)
        assert np.all((rank[i]>=1)&(rank[i]<=len(y)))
        h=y[top[i]]
        assert (h.any(1)==(rank[i]<=3)).all()
        assert ((h.argmax(1)+1==rank[i])|(rank[i]>3)).all()
        np.testing.assert_allclose(m[i],100*np.stack([1/rank[i],rank[i]==1,h.sum(1)/y.sum()],1),rtol=0,atol=1e-12)
def assess(f,j):
    m=f['scores'][:,j];q=avg(m)
    return dict(key=str(f['keys'][j]),m=fmt(q.mean(0)),s=fmt(q),n=int((f['rank'][:,j]==1).sum()),ties=int((f['ties'][:,j]>1).sum()),expect=float(avg(f['expected_hit_random_tie'][:,j]).mean()))
def folds():
    # A connected component is kept together even when only a subset of its targets repeats.
    parts=[]
    for i in range(3):
        pending=set(np.where(G==i)[0])
        while pending:
            group={min(pending)}
            while True:
                nodes=set().union(*(set(E[x]['targets']) for x in group))
                new={x for x in pending if set(E[x]['targets'])&nodes}
                if new==group:break
                group=new
            parts.append(sorted(group))
            pending-=group
    return parts
def search(kind):
    # Hold-out estimation across full jobs, never personalized at inference.
    splits={'domain':[np.where(G==i)[0].tolist() for i in range(3)],'family':folds()}
    choices={};counts={}; allbest={}; alln=0;front=[]
    def update(pool,name,score,asset):
        last=pool.get(name)
        if last is None or last[0]<score-1e-10:pool[name]=score,asset()
    for arm in MAIN:
        f=fetch(arm,kind)
        verify(f)
        m=f['scores']
        g,macro=aggregate(m);mean=macro.mean(1);idx=f['keys'].tolist()
        good=(f['ties']==1).all(0)
        delta=g-old
        min9=delta.min((1,2))
        weak=(min9>=-1e-9)&(delta.max((1,2))>1e-9)
        strict=min9>1e-9
        counts[arm]=dict(total=len(idx),all9=int(strict.sum()),weak9=int(weak.sum()),weak9_untied=int((weak&good).sum()),all9_native=int(((g-native)>1e-9).all((1,2)).sum()))
        alln+=len(idx)
        for name,arr in [('mean3',mean),('no_first_ties',np.where(good,mean,-1e6)),('min9_vs_old',min9),('weak9_mean',np.where(weak,mean,-1e6)),('MRR',macro[:,0]),('Hit@1',macro[:,1]),('Recall@3',macro[:,2])]:
            j=int(arr.argmax())
            if arr[j]<-1e5: continue
            res=assess(f,j)
            front.append(dict(arm=arm,objective=name,id=idx[j],value=arr[j],MRR=macro[j,0],Hit1=macro[j,1],Recall3=macro[j,2],min9=min9[j],first_ties=res['ties']))
            update(allbest,name,arr[j],lambda:res)
        for mode,parts in splits.items():
            for n,group in enumerate(parts):
                i=G[group[0]]
                use=np.where((G==i)&~np.isin(np.arange(75),group))[0]
                # Only the training sources/remaining events contribute to this choice.
                trains=[g[:,k] for k in range(3) if k!=i]
                if len(use):trains.append(m[use].mean(0))
                perf=np.mean(trains,axis=(0,2))
                j=int(perf.argmax())
                update(choices,(mode,n),perf[j],lambda:(idx[j],m[group,j].copy()))
    out={}
    rows=[]
    for mode,parts in splits.items():
        held=np.zeros((75,3));coverage=np.zeros(75)
        choices_log=[]
        for n,group in enumerate(parts):
            perf,(key,m)=choices[(mode,n)]
            coverage[group]+=1
            held[group]=m
            choices_log.append(dict(source=SOURCES[G[group[0]]],size=len(group),rule=key,test=fmt(m.mean(0)),train=float(perf)))
            for event,met in zip(group,m):
                rows.append(dict(mode=mode,fold=n,source=SOURCES[G[event]],event=E[event]['event'],targets='|'.join(E[event]['targets']),key=key,train_mean=perf,MRR=met[0],hit1=met[1],recall3=met[2]))
        assert (coverage==1).all()
        out[mode]=dict(folds=choices_log,m=fmt(avg(held).mean(0)),s=fmt(avg(held)))
    table(kind+'_holdout',rows);table(kind+'_leaders',front)
    write(kind+'_search',dict(total=alln,counts=counts,best={k:v[1] for k,v in allbest.items()},held=out))
    print(kind,alln,allbest['mean3'],out['domain']['m'],out['family']['m'],flush=True)
def idx(key):return F[key.split('/')[0]],K[key]
def q(key):
    f,j=idx(key);return f['scores'][:,j]
def summary(key):return assess(*idx(key))
def chief(key,i):
    f,j=idx(key)
    return [E[i]['candidates'][x] for x in f['top'][i,j]]
def contrast(what,new,ref):
    d=q(new)-q(ref);g=avg(d);ci=paired(d)
    first=[];better=[];worse=[];results=[]
    for x,e in enumerate(E):
        code=SOURCES[e['i']]+' '+e['event']
        n=chief(new,x);r=chief(ref,x)
        if n[0]!=r[0]:first.append(code)
        if d[x,1]>0:better.append(code)
        if d[x,1]<0:worse.append(code)
        if n!=r or np.any(d[x]):
            results.append(dict(test=what,source=SOURCES[e['i']],event=e['event'],targets='|'.join(e['targets']),old='|'.join(r),new='|'.join(n),old_rank=round(100/q(ref)[x,0]),new_rank=round(100/q(new)[x,0]),d_MRR=d[x,0],d_Hit1=d[x,1],d_Recall3=d[x,2]))
    changes.extend(results)
    i,j=np.unravel_index(g.argmin(),g.shape)
    return dict(name=what,new=new,ref=ref,d=fmt(g.mean(0)),s=fmt(g),ci=fmt(ci),worst=f'{SOURCES[i]} {MET[j]}',min=float(g.min()),win=int((d[:,0]>0).sum()),lose=int((d[:,0]<0).sum()),changed=len(first),hit_new=better,hit_lost=worse)
def put(name,new,ref):
    contrasts.append(contrast(name,new,ref))
def core():
    rows=[]
    for key in [a+'/'+spec for spec in [A,B] for a in MAIN]:
        rows.append(summary(key))
    write('main',rows)
    for a in MAIN:
        key=a+'/4x8/'
        for c in ['lse4','second']:
            for w in ['ema60','avg']:put(f'{a} · {c} 对 raw · {w}',key+c+'/max/'+w,key+'raw/max/'+w)
            put(f'{a} · {c} 等权对 EMA',key+c+'/max/avg',key+c+'/max/ema60')
        for w in ['ema60','avg']:
            put(f'{a} · second 对 lse4 · {w}',key+'second/max/'+w,key+'lse4/max/'+w)
        put(f'{a} · 简式对主式',a+'/'+B,a+'/'+A)
    for spec in [A,B]:
        for n,p,t in [('polarity','pair','反号'),('polarity_noATF','pair_noATF','反号·绕过'),('pair_noATF','pair','绕过·正'),('polarity_noATF','polarity','绕过·反')]:
            put(t+' · '+spec,n+'/'+spec,p+'/'+spec)
        for a in ['pair','polarity']:
            if a+'_postOnly' in F:
                put(a+' · 加前文 · '+spec,a+'/'+spec,a+'_postOnly/'+spec)
                full='full/'+spec.split('/',1)[1]
                put(a+' · 加前文 · '+full,a+'/'+full,a+'_postOnly/'+full)
    put('主式对原生组合','polarity/'+A,'base/full/raw/lme1/r3')
    put('简式对原生组合','polarity/'+B,'base/full/raw/lme1/r3')
    write('contrasts',contrasts)
    table('changed_events',changes)
    write('native',summary('base/full/raw/lme1/r3'))
    write('cross', [summary(a+'/4x8/'+c+'/max/'+w) for a in MAIN for c in ['raw','lse4','second','top2'] for w in ['r1','r2','r3','ema60','avg']])
    table('main_events', (dict(rule=r['key'],source=SOURCES[e['i']],event=e['event'],truth='|'.join(e['targets']),rank=round(100/q(r['key'])[i,0]),top='|'.join(chief(r['key'],i)),**dict(zip(MET,q(r['key'])[i]))) for r in rows for i,e in enumerate(E)))
def inspect_stability():
    rows=[];individual=[]
    for a in MAIN:
        st=['shift'] if a.endswith('ATF') else ['shift','phase','perm','time']
        for spec in (A,B):
            original=summary(a+'/'+spec)
            for kw in st:
                off=([-16,-8,-4,4,8,16] if kw=='shift' else (range(1,8) if kw=='phase' else (17,23,47)))
                for tests in ([off,[-32,-16,-8,-4,-1,1,4,8,16,32]] if kw=='shift' and not a.endswith('ATF') else [off]):
                    keys=[a+'_'+kw+str(v)+'/'+spec for v in tests]
                    m=np.array([avg(q(k)).mean(0) for k in keys])
                    center=avg(q(a+'/'+spec)).mean(0)
                    changes_1=[sum(chief(k,x)[0]!=chief(a+'/'+spec,x)[0] for x in range(75)) for k in keys]
                    rows.append(dict(arm=a,kind=kw,n=len(keys),spec=spec,offsets=list(tests),avg=fmt(m.mean(0)),worst=fmt(m.min(0)),bad=[int(tests[i]) for i in m.argmin(0)],d=fmt(m.mean(0)-center),w=fmt(m.min(0)-center),top1=changes_1))
                    for k,v,diff,c in zip(keys,tests,m,changes_1):
                        individual.append(dict(arm=a,setting=kw,n=len(keys),value=v,rule=spec,**dict(zip(MET,diff)),top1_changed=c))
    write('stability',rows);table('perturbations',individual)
    arms=[];control=[]
    for a,j in JOBS.items():
        anchor='polarity' if j.transform.startswith('neg') else 'pair'
        if j.stage=='shift_atf':anchor+='_noATF'
        if j.window=='base':anchor='base_neg' if anchor=='polarity' else 'base'
        different=sum(bounds(e['start'],e['stop'],(21384,449919,172801)[e['i']],j)!=bounds(e['start'],e['stop'],(21384,449919,172801)[e['i']],JOBS[anchor]) for e in E)
        for spec in (A,B):
            if j.window in ('base','pastOnly'):spec='full/'+spec.split('/',1)[1]
            k=a+'/'+spec;d=q(k)-q(anchor+'/'+spec)
            m=avg(q(k));g=avg(d);rank=(d[:,0]>0).sum()
            arms.append(dict(arm=a,stage=j.stage,spec=spec,control=anchor,description=j.goal,windows_changed=different,**dict(zip(MET,m.mean(0))),**{'d_'+x:v for x,v in zip(MET,g.mean(0))},min9=g.min(),rank_wins=rank,rank_losses=int((d[:,0]<0).sum()),top1_changed=sum(chief(k,x)[0]!=chief(anchor+'/'+spec,x)[0] for x in range(75)),**{s+'_'+z:y for s,ms in zip(SOURCES,m) for z,y in zip(MET,ms)}))
    table('all_arms',arms)
def intake():
    global old,native
    for arm in JOBS:
        if not (P/'pilot'/arm/'events.npz').is_file():continue
        f=fetch(arm)
        verify(f);F[arm]=f
        for j,n in enumerate(f['keys']):K[n]=j
    data=[]
    for e in E:
        with np.load(LOCAL/'cache/base'/(uid(e)+'.npz')) as a:
            data.append(evaluate(a['native'].astype(float).max(0,keepdims=True),e))
    key='base/full/raw/lme1/r3'
    base=F['base']
    K[key]=len(base['keys'])
    base['keys']=np.r_[base['keys'],np.array([key])]
    for name,v in zip(['scores','top','rank','ties','expected_hit_random_tie'],zip(*data)):
        base[name]=np.concatenate([base[name],np.stack(v)],1)
    old=avg(q('polarity/'+A));native=avg(q(key))
    with np.load(src/'previous/runs/events.npz') as arc:
        for n,u in [(key,'base/lme/r3'),('polarity/'+A,'polarity/left4right8.rel4-max/rev0.6')]:
            np.testing.assert_allclose(q(n),100*arc['scores'][:,arc['names'].tolist().index(u)],rtol=0,atol=1e-12)
    print('verified pilot',len(F),len(K)-1,'native',native.mean(0),'reference',old.mean(0))
    core()
    if len(F)==197:
        assert len(K)-1==13968
        inspect_stability()
F={};K={};contrasts=[];changes=[]
if __name__=='__main__':
    intake()
    for k in sys.argv[1:]:search(k)
