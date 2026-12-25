"""Pre-aggregation diagnostic. Use the frozen TSB_AD/models/_mr_trace.py of 2f1dde4.
python3 intervene.py probe; python3 intervene.py full. No labels enter inference.
"""
from pathlib import Path
import sys,os,hashlib,time,json,csv,math
import numpy as np, pandas as pd, torch
root=Path(os.getenv("EVAL_ROOT","/data1/zhangchen/2026-12-21/mr-trace-zs"))
sys.path.insert(0,str(root/'TSB_AD/models'))
import _mr_trace as mr
if tuple(int(k) for k in torch.__version__.split('.')[:2])<(2,4):
    mr.bf16_autocast=lambda x: False
    mr.triton=None
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(1)
device="cuda"
weights=root/'MR-TRACE-19k.pt'
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
model=mr.build_model(torch.load(weights,map_location='cpu',weights_only=True)).to(device)
data=Path(os.getenv("TSB_DATA","/data1/zhangchen/2026-11-26/benchmarks/TSB-AD-M"))
D=(1,8,32)
def raw_norm(y,base):
    q=np.quantile(base,[.25,.5,.75],axis=0); iq=q[2]-q[0]
    den=np.where(iq>=1e-3,np.maximum(1e-3,iq/1.349),1.).astype('f')
    return np.clip((y-q[1].astype('f'))/den,-30.,30.)
def read(x,ref=None,ablate=False):
    v=torch.from_numpy(np.ascontiguousarray(x)).to(device)
    t=v.shape[1]; b,_,n=v.shape
    y=v.transpose(1,2); seen=torch.ones_like(y,dtype=torch.bool)
    clock=torch.arange(t,device=device,dtype=torch.float64).expand(b,-1)
    rows=torch.ones_like(clock,dtype=torch.bool)
    feats,masks,clocks,ok,obs={},{},{},{},{}
    for d in D:
        feats[d],masks[d],obs[d]=model._encode(y,seen,clock,rows,d)
        clocks[d],ok[d]=mr.centers(clock,rows,8*d)
    def head(h):
        step=min(mr.PATCH_TILE,max(1,8192//(b*n*8)))
        return torch.cat([model._decode(h[:,:,j:j+step],obs[1][:,:,j*8:(j+step)*8]) for j in range(0,h.shape[2],step)],1)[:,:t].cpu().numpy()
    fused=model.atf(dict(feats),masks,clocks,ok)
    main=head(fused)
    outs={'z':main}
    if ref is not None:
        np.testing.assert_allclose(main,model(v).cpu().numpy(),atol=1e-5,rtol=1e-6)
    if ablate:
        outs['noATF']=head(feats[1])
        outs['noRel']=head(torch.cat([fused[:,:,:,:256],torch.zeros_like(fused[:,:,:,256:])],-1))
        outs['noTime']=head(torch.cat([torch.zeros_like(fused[:,:,:,:256]),fused[:,:,:,256:]],-1))
        def killstat(mod,ins):
            u=ins[0].clone();u[...,-8:]=0;return (u,)
        h=model.tokenizer.register_forward_pre_hook(killstat)
        try: outs['noStat']=model(v).cpu().numpy()
        finally:h.remove()
        # Preserve the joint decoder but remove all non-local communication before ATF.
        def skip(att,inp,out):return torch.zeros_like(out)
        hooks=[l.channel_attention.register_forward_hook(skip) for l in model.blocks]
        try:outs['noGW']=model(v).cpu().numpy()
        finally:
            for j in hooks:j.remove()
    return outs
def pair(row,validate):
    name=row['file']; assert hashlib.sha256((data/name).read_bytes()).hexdigest()==row['source_sha']
    df=pd.read_csv(data/name).dropna()
    a=df.iloc[:,:-1].values.astype('f')
    labels=df['Label'].to_numpy().astype(bool)
    n,c=a.shape
    assert n==row['n']
    L=2048;start=32*((n-L)//64)
    a=a[start:start+L]
    y=labels[start:start+L]
    x=mr.normalize_windows(a[None])[0]
    values=[]
    for d in (8,32):
        pool=a.reshape(-1,d,c).mean(1,dtype='d').astype('f')
        # A->B replaces each block by its mean but freezes original normalization.
        # B->C changes only the center/scale. C->D removes repeat copies.
        # A,B,C,D aligned over the same 2048 raw timestamps without maximum recovery.
        b=np.repeat(raw_norm(pool,a),d,axis=0)
        small=mr.normalize_windows(pool[None])[0]
        e=np.repeat(small,d,axis=0)
        if d==8:
            base=read(x[None],validate,True)
        out=read(np.stack((b,e)))
        last=read(small[None],None,True)
        states={'A':base['z'][0],'B':out['z'][0],'C':out['z'][1],'D':np.repeat(last['z'][0],d)}
        rr=dict(file=name,n=n,channels=c,start=start,source=name.split('_')[1],d=d,abnormal=y.mean(),uniq=row['source_sha'])
        for k,z in states.items():
            rr[k]=float(z.mean())
            rr[k+'_sd']=float(z.std())
        for prev,nxt in [('A','B'),('B','C'),('C','D'),('A','D')]:
            rr[prev+nxt+'_abs']=float(np.mean(abs(states[nxt]-states[prev])))
        for tag in last:
            a0=base[tag][0]
            a1=np.repeat(last[tag][0],d)
            rr[tag+'_absmean']=float(abs(a0.mean()-a1.mean()))
            rr[tag+'_mae']=float(abs(a0-a1).mean())
            rr[tag+'_native']=float(a0.mean())
            rr[tag+'_native_impact']=float(abs(a0-states['A']).mean())
            rr[tag+'_coarse_impact']=float(abs(a1-states['D']).mean())
            rr[tag+'_diff_sd']=float(a1.std()-a0.std())
        rr['nrm_changed']=float(np.mean(np.abs(b-e)))
        rr['short_patch_count']=len(small)//8
        rr['switch']=float(np.mean((np.ptp(np.quantile(a,[.25,.75],axis=0),axis=0)<1e-3)!=(np.ptp(np.quantile(pool,[.25,.75],axis=0),axis=0)<1e-3)))
        rr['channel_sd']=float(np.std(x,axis=0).mean())
        rr['pool_sd']=float(np.std(e,axis=0).mean())
        values.append(rr)
    return values
@torch.inference_mode()
def run():
    table=pd.DataFrame(json.load(open(root/'eva.json')))
    table=table[(table.n>=2048)&(table.channels<=128)].drop_duplicates('source_sha').copy()
    table['src']=table.file.str.split('_').str[1]
    table['idx']=table.groupby('src').cumcount()
    table=table.sort_values(['idx','channels','file'])
    print('samples',len(table),torch.__version__,len(table.src.unique()))
    output=Path('pairs');output.mkdir(exist_ok=True)
    for i,row in enumerate(table.to_dict(orient='records')):
        path=output/(row['file']+'.json')
        if path.exists():continue
        t=time.time()
        result=pair(row,True if i<4 else None)
        path.write_text(json.dumps(result,allow_nan=False))
        print(i,row['file'][:16],round(time.time()-t,2),round(result[-1]['A'],2),round(result[-1]['D'],2),flush=True)
        if sys.argv[1]=='probe' and i>=2:break
    df=pd.DataFrame([r for item in output.glob('*.json') for r in json.load(open(item))])
    df.sort_values(['file','d']).to_csv('pairs.csv',index=False)
    print(df.groupby('d')[['A','B','C','D','z_absmean','noATF_absmean','noRel_absmean','noStat_absmean','noGW_absmean']].mean().to_string())
if __name__=='__main__':run()
