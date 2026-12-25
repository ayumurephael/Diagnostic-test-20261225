from align import aligned
import numpy as np,pandas as pd,torch,json
from pathlib import Path
from shifted_attention.gw_mm import solve_mm
params=np.array(json.load(open('params.json')))
rng=np.random.default_rng(17)
snaps={};rows=[]
def L1(a,b):return abs(a-b).sum(-1).mean((1,2))
for split in ['test','real','control']:
 for f in sorted(Path('records').glob(split+'-*.npz')):
    data=aligned(f)
    r=data['routes']
    n=r.shape[-1]; b=len(r)
    m=~np.eye(n,dtype=bool)
    r=r.transpose(0,3,1,2,4,5,6,7).reshape(b,5,384,n,n)
    s,g,p,u,p1=r.transpose(1,0,2,3,4)
    gbar=g[...,m].mean(-1)[:,:,None,None]*m+np.eye(n,dtype='float32')
    gamma=np.broadcast_to(params[:,2],(3,8,8,2)).reshape(1,384,1,1)
    def sol(g0):return solve_mm(torch.from_numpy(u),torch.from_numpy(g0).float(),torch.from_numpy(gamma.copy()).float())[0].numpy()
    pbar=sol(gbar)
    p0=sol(np.broadcast_to(np.eye(n,dtype='float32'),g.shape).copy())
    diff=L1(p,pbar);ref=L1(p,p0)
    # Balanced off-diagonal design for additive two-way fits. Projection via sum statistics.
    def shares(v):
        vc=(v-v[...,m].mean(-1)[:,:,None,None])*m
        a=vc.sum(-1);b=vc.sum(-2)
        d=((n-1)*a+b)/(n*(n-2))
        c=((n-1)*b+a)/(n*(n-2))
        fit=(d[...,None]+c[...,None,:])*m
        ss=lambda x:(x*x).sum((1,2,3))
        return ss(fit)/ss(vc)
    a=shares(s.astype(float));b0=shares(p.astype(float))
    for i,meta in enumerate(json.loads(str(data['meta']))):
        src=meta.get('file',f.stem+'-'+str(i))
        rows.append(dict(split=split,source=src,S_add=a[i],pi_add=b0[i],GbarL1=diff[i],GL1=ref[i],Gbar_null=1-pbar[i].sum(-1).mean()))
        name=None
        if len(snaps)==0:name='scm'
        if split=='real' and meta['source'] in ('Exathlon','GECCO') and meta['source'] not in snaps and i==0:name=meta['source']
        if split=='control' and 'controlled' not in snaps:name='controlled'
        if name:
            x=data['x'][i]
            gram=np.corrcoef(x.T)
            L=np.nan_to_num(gram,nan=0.)
            snap=dict(key=f.stem,meta=meta,lag=data['edges'][i].tolist() if split=='test' else None,corr=L.round(3).tolist())
            for k,vv in zip(['S','G','pi'],[s,g,p]):
                vv=vv[i].astype(float)
                snap[k]=np.rint(np.concatenate([vv.mean(0,keepdims=True),vv])*10000).astype(int).tolist()
            snap['patch']=np.rint(data['patch']*10000).astype(int).tolist()
            snaps[name]=snap
df=pd.DataFrame(rows)
df.to_csv('extra.csv',index=False)
stats=df.groupby(['split','source']).mean().groupby('split').mean()
print(stats)
Path('extra.json').write_text(json.dumps(stats.T.to_dict()))
Path('matrices.json').write_text(json.dumps(snaps,separators=(',',':')))
