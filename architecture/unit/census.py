"""Audit every channel-window before inference, with exact deployed float32 inputs."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path('/data1/zhangchen/2026-12-21/mr-trace-zs')
DATA=Path('/data1/zhangchen/2026-11-26/benchmarks/TSB-AD-M')
D=(1,2,4,8,16,32)
def view(x,d):
    starts=np.arange(0,len(x),d)
    if d==1:return x
    stop=np.minimum(starts+d,len(x))
    return (np.add.reduceat(x,starts,axis=0,dtype=np.float64)/(stop-starts)[:,None]).astype(np.float32)
def inds(n):
    last=max(0,n-2048)
    p=list(range(0,last+1,512))
    if p[-1]!=last:p.append(last)
    return p
def read(r):
    f=DATA/r['file']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==r['source_sha']
    df=pd.read_csv(f).dropna()
    assert len(df)==r['n'] and df.columns[-1]=='Label'
    x=df.iloc[:,:-1].values.astype(float).astype(np.float32)
    assert np.isfinite(x).all()
    return x,df['Label'].astype(int).to_numpy()
def stats(r):
    x,_=read(r)
    out=[]
    for d in D:
        a=view(x,d);ii=inds(len(a));step=max(1,256//a.shape[1])
        item=dict(d=d,channels=a.shape[1],n=len(a),windows=len(ii),units=a.shape[1]*len(ii),constant=0,dead=0,zero_var=0,tiny_var=0,floor=0,affected=0,clippable=0,down_affected=0,up_affected=0,down_changed=0,up_changed=0)
        for i in range(0,len(ii),step):
            w=np.stack([a[s:s+2048] for s in ii[i:i+step]])
            lo,med,hi=np.quantile(w,[.25,.5,.75],axis=1)
            span=hi-lo; mx=w.max(axis=1);mn=w.min(axis=1)
            extent=np.maximum(mx-med,med-mn);nz=mx>mn
            def scale(q):return np.where(q>=.001,np.maximum(.001,q/1.349),1.)
            bad=nz&(span<.001)
            item['constant']+=int((~nz).sum())
            item['dead']+=int((~nz&(mx==0)).sum())
            item['zero_var']+=int((nz&(span==0)).sum())
            item['tiny_var']+=int((nz&(span>0)&(span<.001)).sum())
            item['floor']+=int(((span>=.001)&(span<.001349)).sum())
            item['affected']+=int(bad.any(axis=1).sum())
            item['clippable']+=int((bad&(extent>30)).sum())
            for key,c in [('down',1/1024.),('up',1024.)]:
                non_eq=nz&(scale(span)*c!=scale(span*c))
                item[key+'_affected']+=int(non_eq.any(axis=1).sum())
                item[key+'_changed']+=int(non_eq.sum())
        out.append(item)
    return out
if __name__=='__main__':
    rows=json.loads((ROOT/'eva.json').read_text());uq={r['source_sha']:r for r in rows}
    res={}
    with ProcessPoolExecutor(max_workers=8) as pool:
        tasks={pool.submit(stats,r):k for k,r in sorted(uq.items(),key=lambda kv:kv[1]['n']*kv[1]['channels'],reverse=True)}
        for f in as_completed(tasks):
            res[tasks[f]]=f.result()
            print('done',len(res),flush=True)
    out=pd.DataFrame([dict(file=r['file'],source=r['file'].split('_')[1],sha=r['source_sha'],**v) for r in rows for v in res[r['source_sha']]])
    out.to_csv('census.csv',index=False)
    print(out.groupby('d').sum(numeric_only=True).T)
