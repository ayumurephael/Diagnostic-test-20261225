"""Separate the effects of changing routing mass from changing normalized source proportions."""
import numpy as np,pandas as pd,torch,json
from pathlib import Path
from shifted_attention.gw_mm import solve_mm
params=np.array(json.load(open('params.json')))
rows=[]
for split in ['real','test','control']:
 for f in sorted(Path('records').glob(split+'-*.npz')):
    data=np.load(f)
    r=data['routes']
    n=r.shape[-1]; batch=len(r)
    m=~np.eye(n,dtype=bool)
    r=r.transpose(0,3,1,2,4,5,6,7).reshape(batch,5,384,n,n)
    s,g,p,u,p1=r.transpose(1,0,2,3,4)
    gbar=g[...,m].mean(-1)[:,:,None,None]*m+np.eye(n,dtype='float32')
    gamma=np.broadcast_to(params[:,2],(3,8,8,2)).reshape(1,384,1,1)
    def sol(g0):return solve_mm(torch.from_numpy(u),torch.from_numpy(g0).float(),torch.from_numpy(gamma.copy()).float())[0].numpy()
    pbar=sol(gbar)
    p0=sol(np.broadcast_to(np.eye(n,dtype='float32'),g.shape).copy())
    for i,meta in enumerate(json.loads(str(data['meta']))):
        src=meta.get('file',f.stem+'-'+str(i))
        gi=g[i]*m
        def mix(v):
            den=np.maximum((v.sum(-1)**2-(v**2).sum(-1)).sum(),1e-10)
            return float(((v@gi)*v).sum()/den)
        pm=p[i].sum(-1,keepdims=True)
        row=dict(split=split,source=src,redundancy=mix(p[i]))
        for key,alt in [('Gbar',pbar),('I',p0)]:
            a=alt[i]; am=a.sum(-1,keepdims=True); assert ((pm>0)==(am>0)).all()
            matched=a*pm/np.maximum(1e-20,am)
            row[key+'_raw']=mix(a);row[key+'_matched']=mix(matched)
            row[key+'_mass_shift']=float(abs(pm-am).mean())
            row[key+'_matched_L1']=float(abs(p[i]-matched).sum(-1).mean())
        rows.append(row)
df=pd.DataFrame(rows)
df.to_csv('mass_probe.csv',index=False)
stats=df.groupby(['split','source']).mean().groupby('split').mean()
print(stats.T)
Path('mass_probe.json').write_text(json.dumps(stats.T.to_dict()))
