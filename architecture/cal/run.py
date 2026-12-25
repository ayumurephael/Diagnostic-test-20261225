from pathlib import Path
import argparse,json,csv,hashlib,sys,time,os
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from policy import D,c,SP,restored,penalties,mild,counter,alternative
from vusgrid import grade_many
from archive import get,FILES,level,ranges
here=Path(__file__).resolve().parent
os.chdir(here)
runs=here.parents[1]
cache=runs/'2026-12-18-gw19-publication/EXP_GW_SRSA_261218/results/logits'
def load(k):return get(here/k,*FILES[k],True)
index=json.loads(load('index.json'))
def now():return time.strftime('%T')
def one(k,task):
    n,period,events,root=task
    raw=level(root/(k+'.xz'),index[k])
    z=restored(raw,n)
    on,ok,H,U,V,E,release,pen=penalties(z)
    y=np.zeros(n,dtype=int)
    for a,b in events:y[a:b]=1
    valid=y==0
    positive=y==1
    result={}
    tail=[]
    diag=[]
    # Inputs to the inference functions are limited to raw logits and z.
    plain=SP(z)
    weighted=SP(z-pen) if on else mild(z)
    if not on:
        order=np.argsort(weighted,axis=0)
        cols=np.arange(n)
        weighted[order[0],cols]*=.5
        weighted[order[-1],cols]*=.5
        weighted*=1.2
    Hraw=np.zeros((6,3))
    for i,d in enumerate(D):
        if ok[i]:
            Hraw[i]=np.median([c._stats(t) for t in np.array_split(raw[f'z{d}'],8)],axis=0)
    tm=lambda a:float(np.exp(a[ok]).mean()) if ok.any() else 0.
    for i,d in enumerate(D):
        row=dict(d=int(d),ok=int(ok[i]),H=H[i],U=U[i],V=V[i],penalty=float(np.median(pen[i])),
                 raw_gate=tm(Hraw[:,1]),gate=tm(U),raw_H=Hraw[i,0],raw_U=Hraw[i,1],raw_V=Hraw[i,2],
                 active=int(on),raw_active=int(c._active(Hraw,ok)))
        for name,mask in [('normal',valid),('event',positive)]:
            for tag,e in [('pre',plain),('post',weighted)]:
                a=e[i,mask]
                row[f'{name}_{tag}_mean']=a.mean()
                row[f'{name}_{tag}_share']=a.sum()/max(e[:,mask].sum(),1.e-30)
        diag.append(row)
    dist={}
    def flush():
        result.update(grade_many(y,dist,period))
        dist.clear()
    def add(key,x):
        dist[key]=MinMaxScaler().fit_transform(x[:,None]).ravel()
        if len(dist)==16:flush()
    for key,x in counter(raw,z):add(key,x)
    flush()
    for key,x,p in alternative(z):
        add(key,x)
        if p is None:continue
        for d,r in zip(D,p):
            tail.append(dict(method=key,d=int(d),fpr1=(r[valid]<=.01).mean(),fpr5=(r[valid]<=.05).mean(),
                             tpr1=(r[positive]<=.01).mean(),tpr5=(r[positive]<=.05).mean()))
    flush()
    return k,result,tail,diag

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--logits',type=Path,default=cache)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    load('vusgrid.py')
    original=json.loads(load('baseline.json'))
    assert original['step']==19000
    events=ranges(load('events.csv'),'stop')
    assert events==ranges(load('event2.csv'),'end_exclusive')
    fns=original['series']
    q={}
    checked={r['file']:float(r['VUS-PR']) for r in csv.DictReader(open('replayed.csv'))}
    for row in fns:
        k=row['source_sha']
        task=row['n'],row['period'],events[row['file']],args.logits
        assert k not in q or q[k]==task
        q[k]=task
    assert len(fns)==180 and len(q)==164
    print(now(),'Starting',len(q),flush=True)
    db={}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        jobs=[ex.submit(one,k,task) for k,task in sorted(q.items(),key=lambda pair:-pair[1][0])]
        for j,f in enumerate(as_completed(jobs),1):
            k,scores,tail,diag=f.result()
            db[k]=(scores,tail,diag)
            if j%10==0: print(now(),j,'/',len(q),flush=True)
    out=[]; freq=[]; diagnostics=[]
    for row in fns:
        info=dict(file=row['file'],sha=row['source_sha'],source=row['dataset'],n=row['n'],period=row['period'])
        s,t,di=db[row['source_sha']]
        assert abs(s['self']-checked[row['file']])<1.e-10,(row['file'],s['self'],checked[row['file']])
        out.append(dict(**info,active=di[0]['active'],raw_active=di[0]['raw_active'],**s))
        freq.extend(dict(**info,**v) for v in t)
        diagnostics.extend(dict(**info,**v) for v in di)
    a=pd.DataFrame(out)
    a.to_csv('per_file.csv',index=False)
    pd.DataFrame(freq).to_csv('tail.csv',index=False)
    pd.DataFrame(diagnostics).to_csv('streams.csv',index=False)
    print(now(),a.shape,a.iloc[:,7:].mean().mul(100).round(5).to_string())