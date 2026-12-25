"""MR-TRACE(ZS) 19k fixed-route probe. Run with the archived model tree; no training."""
import os,time,types,sys,io,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from shifted_attention.evaluation.mr_trace import _load
from shifted_attention.evaluation.softplus import normalize_window
from shifted_attention.gw_mm import solve_mm
from shifted_attention.gw_srsa import _unit
import scm
base=Path('/data1/zhangchen')
release=base/'2026-12-04/release-2016k-data-generator'
weights=base/'2026-12-18/mr-trace-submission/MR-TRACE-19k.pt'
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
assert json.loads((release/'COMPLETE.json').read_text())['source']['sha']=='3b31e5a33301e04f8606b601302814d08711d55e'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.manual_seed(17)
device='cuda'
model=_load(device,str(weights))
record=[]
orig={}
patch=None
mode='base'
def hooked(self,z,v,report=False):
    global patch
    r=orig[self](z,v,True)
    pi=r['weights']
    null=r['null']
    if mode=='base':
        record.append(torch.stack([r['score'],r['gram'],pi,r['gain'],r['iterations'][0]],1))
        if patch is None:
            with torch.autocast(device,enabled=False):
                # Recompute projection in the same outer autocast context below.
                pass
            q,k=self._route_inputs(z,None,None,torch.float32)
            with torch.autocast(device,enabled=False):
                q=_unit(q,v.transpose(1,2)[:,None,None],self.floor)[0]
                k=_unit(k,v.transpose(1,2)[:,None,None],self.floor)[0]
                patch=(q@k.transpose(-1,-2))[0,0,0].cpu().numpy()
    elif mode=='identity':
        with torch.autocast(device,enabled=False):
            pi,null=solve_mm(r['gain'],torch.eye(pi.shape[-1],device=pi.device).expand_as(pi),r['gamma'][None,:,:,None,None],self.eps_mm)
    return pi,null
for block in model.blocks:
    m=block.channel_attention
    orig[m]=m._routes
    m._routes=types.MethodType(hooked,m)
dest=Path('records');dest.mkdir(exist_ok=True)
params=[]
for att in orig:
    params.append([torch.tanh(att.eta).tolist(),(torch.nn.functional.softplus(att.theta)+att.tau_min).tolist(),(torch.nn.functional.softplus(att.xi)+att.gamma_floor).tolist()])
Path('params.json').write_text(json.dumps(params))
@torch.inference_mode()
def infer(kind,index,seq,meta,edges=None,doid=False):
    global mode,patch
    path=dest/f'{kind}-{index:03d}.npz'
    if path.exists():return
    record.clear()
    patch=None
    X=np.stack(seq).astype('float32')
    x=torch.from_numpy(X).to(device)
    b,t,c=x.shape
    def go():
        with torch.autocast(device,dtype=torch.bfloat16,cache_enabled=False):
            return model(x,torch.ones_like(x,dtype=torch.bool),torch.arange(t,device=device,dtype=torch.float64)[None].expand(b,t),torch.ones(b,c,device=device,dtype=torch.bool),tasks='tsad')['anomaly_logits'].float().cpu().numpy()
    mode='base'
    logits=go()
    assert len(record)==24,len(record)
    values=torch.stack(record,dim=1).cpu().numpy().reshape(b,3,8,5,8,2,c,c)
    record.clear()
    a=dict(x=X,meta=json.dumps(meta),logits=logits,routes=values,patch=patch)
    if edges is not None:a['edges']=np.asarray(edges)
    if doid:
        mode='identity'
        a['identity']=go()
        mode='base'
    assert np.isfinite(values).all()
    with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**a)
    path.with_suffix('.tmp').replace(path)
    print(time.strftime('%T'),path,values.shape,'MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
def synthetic(split,k):
    rng=np.random.default_rng(317)
    root=release/split
    receipts=sorted((root/'receipts').glob('n008-*.json'))
    keys=set()
    count={f:0 for f in scm.FAMILIES}
    output=[]
    for i in rng.permutation(len(receipts)):
        row=json.loads(receipts[i].read_bytes())
        for v in row['rows']:
            family=v['family']
            key=family,v['ancestor']
            if count[family]>=k or key in keys or v['acquisition']!='complete' or v['T']!=1024: continue
            with open(root/row['public'],'rb') as f:
                f.seek(v['input_offset'])
                with np.load(io.BytesIO(f.read(v['input_size']))) as src:
                    if not src['observed'].all() or not np.all(np.diff(src['time'])==1): continue
                    x=src['values']
            w=scm.world(split,8,family,v['ancestor'])
            cnt,parents,lags=w.args[:3]
            edge=np.zeros((8,8),int)
            for ix in range(8):
                edge[ix,parents[ix,:cnt[ix]]]=lags[ix,:cnt[ix]]
            np.fill_diagonal(edge,0)
            if edge.max()==0:continue
            meta={k:v[k] for k in ['id','family','ancestor','mode','N','T','K']}
            meta['receipt']=receipts[i].name
            output.append((x,meta,edge));keys.add(key);count[family]+=1
            if len(output)%8==0:
                xx,mm,ee=zip(*output[-8:])
                infer(split,len(output)//8-1,xx,mm,ee,doid=len(output)<=16)
            if len(output)==4*k:
                print(count)
                return
    raise ValueError(count)
def control():
    for batch in range(4):
        xx=[]
        for j in range(8):
            r=np.random.default_rng(2026+batch*8+j)
            a,b,c,d,g,h=r.normal(size=(6,1024))
            lag=[1,4,8,16][batch]
            b=.85*np.roll(a,lag)+.5*b
            c=.85*np.roll(b,lag)+.5*c
            d=.85*np.roll(a,lag)+.5*d
            x=np.stack([a,b,c,d,a,-a,np.roll(a,128),h],axis=1)
            xx.append(normalize_window(x.astype('float32'))[0])
        infer('control',batch,xx,[{'lag':lag,'seed':2026+batch*8+j} for j in range(8)],doid=True)
def real():
    seen=set();count={}
    for row in json.loads(Path('eva.json').read_bytes()):
        name=row['file'];family=name.split('_')[1];c=row['channels'];n=row['n']
        if not (6<=c<=26 and n>=2048) or row['source_sha'] in seen or count.get(family,0)>=3:continue
        src=base/'2026-11-26/benchmarks/TSB-AD-M'/name
        assert hashlib.sha256(src.read_bytes()).hexdigest()==row['source_sha']
        df=pd.read_csv(src).dropna()
        raw=df.iloc[:,:-1].values.astype('float32')
        y=df.Label.to_numpy()
        assert len(raw)==n
        starts=[0,int(np.clip(np.argmax(y)-512,0,n-2048))]
        starts=sorted(set(starts))
        xx=[normalize_window(raw[s:s+2048])[0] for s in starts]
        mm=[dict(file=name,source=family,start=s,positives=int(y[s:s+2048].sum()),columns=df.columns[:-1].tolist()) for s in starts]
        infer('real',len(seen),xx,mm,doid=True)
        seen.add(row['source_sha']);count[family]=1+count.get(family,0)
    print(count)
if __name__=='__main__':
    print(torch.cuda.get_device_name(),torch.__version__)
    control()
    synthetic('train',24)
    synthetic('test',48)
    real()
    print('DONE')
