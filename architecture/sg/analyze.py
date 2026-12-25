from align import aligned
"""Frozen diagnostics, independent units are graph worlds or original files."""
import json,sys,numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from shifted_attention.gw_mm import solve_mm
import torch
rng=np.random.default_rng(621)
params=np.array(json.load(open('params.json')))
names=['S','G','pi','gain','pi1']
def cossim(x,y):
    x=x-x.mean(0); y=y-y.mean(0)
    return (x/np.maximum(1e-10,np.linalg.norm(x,axis=0))).T@(y/np.maximum(1e-10,np.linalg.norm(y,axis=0)))
def corr(a,b):
    v=rankdata(a,axis=-1);w=rankdata(b,axis=-1)
    v-=v.mean(-1,keepdims=True);w-=w.mean(-1,keepdims=True)
    return (v*w).sum(-1)/np.maximum(1e-15,np.linalg.norm(v,axis=-1)*np.linalg.norm(w,axis=-1))
def auc(y,p):
    t=y.sum(); n=y.size-t
    r=rankdata(p,axis=-1)
    return ((r*y).sum(-1)-t*(t+1)/2)/t/n
def direct(e,p):
    mask=e & (~e.T)
    d=(p-p.swapaxes(-1,-2))[...,mask]
    return ((d>0)+.5*(d==0)).mean(-1)
def row_auc(e,p):
    a,b=[],[]
    for i in range(len(e)):
        m=np.arange(len(e))!=i
        y=e[i,m]
        if 0<y.sum()<len(y):a.append(auc(y,p[...,i,m]))
    return np.mean(a,axis=0)
def note(what,v):
    print(what,json.dumps(v,ensure_ascii=False),flush=True)
def CI(v):
    x=np.asarray(v); x=x[np.isfinite(x)]
    return [float(x.mean())]+np.quantile(x[rng.integers(len(x),size=(3000,len(x)))].mean(1),[.025,.975]).tolist()
def describe(frame,columns):
    return {k:CI(frame[k]) for k in columns}
def suffix(ix):
    return [int(j)+1 for j in np.unravel_index(ix,(3,8,8,2))]
def save(d,path):
    Path(path).write_text(json.dumps(d,allow_nan=False,ensure_ascii=False,default=float))
summary={}
layers=[];snap={}; records=[]
C=[];X={};Y={};HM={};insight=[]
for split in ('train','test','real','control'):
    lst=[]; heads=[]; feat=[];Ys=[]
    for f in sorted(Path('records').glob(split+'-*.npz')):
        data=aligned(f)
        r=data['routes']
        # [B,3,8,5,8,2,N,N] -> [B,5,384,N,N]
        n=r.shape[-1]; b=len(r)
        m=~np.eye(n,dtype=bool)
        r=r.transpose(0,3,1,2,4,5,6,7).reshape(b,5,384,n,n)
        # Hold S and gains fixed while replacing G with the identity.
        u=torch.from_numpy(r[:,3]); g=torch.eye(n).expand_as(u)
        gamma=np.broadcast_to(params[:,2],(3,8,8,2)).reshape(1,384,1,1)
        p0=solve_mm(u,g,torch.from_numpy(gamma.copy()).float())[0].numpy()
        xdat=data['x']; ed=data['edges'] if 'edges' in data else None
        for i,meta in enumerate(json.loads(str(data['meta']))):
            x=xdat[i].astype(float)
            c=cossim(x,x); d=np.diff(x,axis=0)
            ref=abs(cossim(d,d))
            lag=np.max([np.abs(cossim(x[t:],x[:-t])) for t in range(1,17)],axis=0)
            s,g,p,u,p1=r[i]
            avg=r[i].mean(1)
            g0=g.copy();g0[:,~m]=0
            baseline=p0[i]
            rows=meta.copy()
            rows.update(split=split,key=f.stem+'-'+str(i))
            if 'columns' in rows:rows.pop('columns')
            if split!='control':
                for nm,vv in zip(names,avg):
                    rows[nm+'_abs']=corr(vv[m],abs(c[m]))
                    rows[nm+'_diff']=corr(vv[m],ref[m])
                    rows[nm+'_lag']=corr(vv[m],lag[m])
                    rows[nm+'_signed']=corr(vv[m],c[m])
                rows.update(null=1-p.sum(-1).mean(),live=(p>0).sum(-1).mean(),gain_live=(u>0).sum(-1).mean(),p0_live=(baseline>0).sum(-1).mean(),p0_null=1-baseline.sum(-1).mean(),mm_L1=abs(p1-p).sum(-1).mean(),off_G_L1=abs(p-baseline).sum(-1).mean(),G_off=g[:,m].mean(),pi0_abs=corr(baseline.mean(0)[m],abs(c[m])))
                # Mean query-wise cross-source redundancy among non-self pairs,
                # normalized by total distinct-pair mass.
                def mix(v):
                    den=np.maximum((v.sum(-1)**2-(v**2).sum(-1)).sum(),1e-10)
                    return float(((v@g0)*v).sum()/den)
                rows.update(redundancy=mix(p),redundancy0=mix(baseline))
                if 'identity' in data:
                    h=data['logits'][i];a=data['identity'][i]
                    rows.update(noG_logit=np.mean(abs(h-a)),noG_rank=corr(h,a),noG_rel=np.mean(abs(h-a))/(h.std()+1e-10))
                loc=r[i].reshape(5,3,8,16,n,n).mean(3)
                for ii,nm in enumerate(['S','G','pi']):
                    for di,dd in enumerate((1,8,32)):
                        for layer in range(8):
                            vv=loc[ii,di,layer]
                            q=dict(key=rows['key'],split=split,layer=layer+1,d=dd,metric=nm,rho=corr(vv[m],abs(c[m])),diff=corr(vv[m],ref[m]))
                            if ed is not None:
                                q['auc']=auc((ed[i]>0)[m],vv[m]);q['orientation']=direct(ed[i]>0,vv)
                            layers.append(q)
            if ed is not None:
                e=ed[i]>0
                scores=avg.tolist()
                measures={**dict(zip(names,avg)),'lag':lag,'corr':abs(c),'diff':ref,'pi0':baseline.mean(0)}
                for nm,v in measures.items():
                    rows[nm+'_auc']=auc(e[m],v[m]);rows[nm+'_dir']=direct(e,v)
                    rows[nm+'_row']=row_auc(e,v)
                    perm=rng.permutation(n)
                    rows[nm+'_shuffled']=auc(e[m],v[np.ix_(perm,perm)][m])
                # all 384 units held out, no selecting on test
                heads.append(np.stack([auc(e[m],r[i,:3][...,m]),direct(e,r[i,:3])]))
                feat.append(np.concatenate([r[i,:3][...,m].reshape(1152,-1).T,lag[m,None],abs(c[m,None]),ref[m,None]],axis=1))
                Ys.append(e)
                if split=='test' and len(lst)==0:
                    snap['test0']=dict(meta=rows,E=ed[i].tolist(),corr=c.tolist(),avg=avg.tolist(),raw=r[i,:3].tolist(),patch=data['patch'].tolist())
            if split=='control':
                pairs={'copy':(4,0),'inverse':(5,0),'offset128':(6,0),'direct':(1,0),'reverse':(0,1),'chain':(2,0),'fork':(3,1),'independent':(7,0)}
                for nm,(recv,src) in pairs.items():
                    vals=r[i,:3,:,recv,src]
                    C.append(dict(key=rows['key'],lag=meta['lag'],pair=nm,S=vals[0].mean(),G=vals[1].mean(),pi=vals[2].mean(),pi0=baseline[:,recv,src].mean(),corr=c[recv,src]))
                if not lst:snap['control0']=dict(corr=c.tolist(),avg=avg.tolist(),raw=r[i,:3].tolist(),patch=data['patch'].tolist())
            if split=='real' and (meta['source']=='Exathlon' or not lst) and 'real_'+meta['source'] not in snap:
                snap['real_'+meta['source']]=dict(meta=meta,corr=c.tolist(),avg=avg.tolist(),raw=r[i,:3].tolist(),patch=data['patch'].tolist())
            lst.append(rows)
    df=pd.DataFrame(lst);records.append(df)
    if split in ('train','test'):
        HM[split]=np.array(heads)
        X[split]=np.array(feat);Y[split]=np.array(Ys)
        table=describe(df,[j for j in df.columns if j.endswith(('_dir','_auc','_row','_shuffled'))])
        table['by_family']=df.groupby('family')[['S_auc','G_auc','pi_auc','lag_auc','corr_auc','S_dir','pi_dir','lag_dir']].mean().T.to_dict()
        summary[split]=table
        note(split,{key:table[key] for key in ['S_auc','G_auc','pi_auc','lag_auc','corr_auc','S_dir','pi_dir','lag_dir']})
    if split in ('test','real'):
        cols=['S_abs','S_signed','G_abs','G_signed','pi_abs','S_lag','G_lag','pi_lag','S_diff','G_diff','pi_diff','pi0_abs','null','live','gain_live','p0_live','p0_null','mm_L1','off_G_L1','G_off','redundancy','redundancy0','noG_logit','noG_rank','noG_rel']
        if split=='real':
            files=df.groupby('file')[cols].mean()
            summary['by_source']=files.groupby(files.index.str.split('_').str[1]).mean().T.to_dict()
            summary['real']=dict(files=len(files),windows=len(df))
            df=files
        summary[split].update(describe(df,cols))
        note(split,[summary[split][k][0] for k in cols])
    if split=='control':
        cs=pd.DataFrame(C)
        cs.to_csv('control.csv',index=False)
        summary['control']=cs.groupby('pair')[['S','G','pi','pi0','corr']].mean().T.to_dict()
        summary['control_lag']=cs.query("pair in ('direct','reverse')").groupby(['pair','lag'])[['S','G','pi']].mean().reset_index().to_dict('records')
        note('control',summary['control'])
records=pd.concat(records,ignore_index=True)
records.to_csv('per_window.csv',index=False)
A=pd.DataFrame(layers).groupby(['split','metric','d','layer']).mean(numeric_only=True).reset_index()
A.to_csv('profiles.csv',index=False)
summary['probe']={}
full=[]
for j,measure in enumerate(['auc','orientation']):
    for k,label in enumerate(['S','G','pi']):
        if j==1 and k==1:continue
        t=HM['train'][:,j,k].mean(0)
        w=HM['test'][:,j,k]
        ix=np.argmax(t)
        summary['probe'][label+'_'+measure]=dict(index=suffix(ix),train=t[ix],test=CI(w[:,ix]),cross=np.corrcoef(t,w.mean(0))[0,1])
        for h in range(384):
            (d,layer,head,slot)=suffix(h)
            full.append([measure,label,[1,8,32][d-1],layer,head,slot,t[h],w[:,h].mean()])
pd.DataFrame(full,columns=['measure','name','scale','layer','head','slot','train','test']).to_csv('heads.csv',index=False)
note('probe',summary['probe'])
summary['linear']={}
mask=~np.eye(8,dtype=bool)
for nm,sl in [('SGpi',slice(0,1152)),('stat',slice(1152,None)),('both',slice(None))]:
    x=X['train'][:,:,sl].reshape(96*56,-1)
    y=Y['train'][:,mask].ravel()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=300,solver='lbfgs'))
    model.fit(x,y)
    score=model.decision_function(X['test'][:,:,sl].reshape(192*56,-1)).reshape(192,56)
    p=np.zeros((192,8,8));p[:,mask]=score
    aa=np.array([auc(e[mask],v[mask]) for e,v in zip(Y['test'],p)])
    ori=np.array([direct(e,v) for e,v in zip(Y['test'],p)])
    summary['linear'][nm]=dict(auc=CI(aa),orientation=CI(ori))
    if nm=='stat':aa0=aa;ori0=ori
    if nm=='both':summary['linear']['delta']=dict(auc=CI(aa-aa0),orientation=CI(ori-ori0))
note('linear',summary['linear'])
save(summary,'summary.json')
save(snap,'snap.json')
print('DONE')
