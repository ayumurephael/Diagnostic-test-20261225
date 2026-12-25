"""Paired views over identical source intervals. Synthetic validation fit and test.
Only 12 scalar parameters are fitted, never update the 19k weights.
Run in same directory as intervene.py on diagnostic node.
"""
from intervene import model,mr,torch,np,pd,Path,json,os
from scipy.special import expit
from scipy.optimize import minimize
def average_precision_score(y,p):
    order=np.argsort(-p)
    last=np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
    tp=np.cumsum(y[order])[last]
    return np.sum(np.diff(np.r_[0,tp])*(tp/(last+1)))/tp[-1]
import io
from collections import Counter
base=Path(os.getenv('RELEASE','/data1/zhangchen/2026-12-04/release-2016k-data-generator'))
assert json.loads((base/'COMPLETE.json').read_text())['source']['sha']=='3b31e5a33301e04f8606b601302814d08711d55e'
ds=(1,2,4,8,16,32)
def sample(split,k=48):
    root=base/split
    files=sorted((root/'receipts').glob('n008-*.json'))
    assert files,root
    used=set();ct=Counter()
    for i in np.random.default_rng(1761).permutation(len(files)):
        r=json.loads(files[i].read_bytes())
        for v in r['rows']:
            family=v['family']; key=(family,v['ancestor'])
            if ct[family]>=k or key in used or v['T']!=2048 or v['acquisition']!='complete':continue
            with open(root/r['public'],'rb') as f:
                def get(tag):
                    f.seek(v[tag+'_offset'])
                    return np.load(io.BytesIO(f.read(v[tag+'_size'])))
                with get('input') as w:
                    if not w['observed'].all() or not (np.diff(w['time'])==1).all():continue
                    x=w['values'].astype('f')
                    assert x.shape==(2048,8)
                with get('target') as w:
                    y=w['Y'].astype(bool);mask=w['Y_known'].astype(bool)
                    assert y.shape==mask.shape==(2048,)
            used.add(key);ct[family]+=1
            yield {**{j:v[j] for j in ['id','family','ancestor','K','mode']},'split':split,'receipt':files[i].name},x,y,mask
            if len(used)==4*k:return
    raise ValueError(ct)
@torch.inference_mode()
def forward(x,nostat=False):
    def mask(mod,ins):
        v=ins[0].clone();v[...,-8:]=0;return (v,)
    if nostat:h=model.tokenizer.register_forward_pre_hook(mask)
    try:
        return model(torch.as_tensor(x,device='cuda')).cpu().numpy()
    finally:
        if nostat:h.remove()
def get_views(split):
    path=Path(split+'.npz')
    if path.is_file():
        with np.load(path) as f:return {k:f[k] for k in f.files}
    records=list(sample(split))
    print(split,len(records),flush=True)
    bank=[]
    for a in range(0,len(records),12):
        ids,x,y,m=zip(*records[a:a+12]);x=np.stack(x)
        w=dict(y=np.stack(y),m=np.stack(m),prefix=forward(x))
        for d in ds:
            v=x.reshape(len(x),-1,d,8).mean(2,dtype='d').astype('f')
            n=mr.normalize_windows(v)
            for key,p in [('full',forward(n)),('same',forward(v)),('nostat',forward(n,True))]:
                w[key+str(d)]=np.repeat(p,d,1)
        bank.append(w);print('processed',a+len(x),flush=True)
    z={k:np.concatenate([w[k] for w in bank]) for k in bank[0]}
    pd.DataFrame([r[0] for r in records]).to_csv(split+'_ids.csv',index=False)
    np.savez_compressed(path,**z)
    return z
def score(y,z):
    p=expit(z)
    return dict(nll=np.mean(np.logaddexp(0,z)-y*z),brier=np.mean((p-y)**2),ap=average_precision_score(y,p),
        neg_mu=z[~y].mean(),pos_mu=z[y].mean(),gap=z[y].mean()-z[~y].mean(),mean=p.mean(),freq=y.mean())
def fit(y,z):
    def loss(ab):
        a,b=ab
        return np.mean(np.logaddexp(0,a*z+b)-y*(a*z+b))
    return minimize(loss,[1,0],bounds=[(0.,None),(None,None)],method='L-BFGS-B',tol=1.e-11).x
if __name__=='__main__':
    valid=get_views('validation');test=get_views('test')
    def take(bank,key):return bank[key][bank['m']].astype('d')
    yt=take(test,'y').astype(bool);yv=take(valid,'y').astype(bool)
    ab={};out=[]
    for key in test:
        if key in ['y','m']:continue
        a,b=fit(yv,take(valid,key));ab[key]=[a,b]
        t=take(test,key)
        for adj,z in [('plain',t),('fit',a*t+b)]:
            out.append(dict(key=key,mode=adj,**score(yt,z),a=a,b=b,**dict(delta=np.mean(abs(t-take(test,'prefix'))))))
    pd.DataFrame(out).to_csv('transfer.csv',index=False)
    Path('affine.json').write_text(json.dumps(ab))
    print(pd.DataFrame(out).round(4).to_string(index=False))
