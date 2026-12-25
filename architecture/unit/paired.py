"""Paired 19k inference interventions. End-to-end six scale scores, without target labels."""
from census import *
import time,torch,types
from scipy.stats import spearmanr
sys.path.insert(0,str(ROOT/'TSB_AD/models'))
import _mr_trace as net
from _mr_trace_weights import load_weights
source=(ROOT/'TSB_AD/models/MR_TRACE.py').read_text()
scoremod=types.ModuleType('scoremod')
exec('import numpy as np\n'+source[source.index('SCALES ='):source.index('class _Reader')],scoremod.__dict__)
try: torch.is_autocast_enabled('cuda')
except TypeError: 
    net.bf16_autocast=lambda x:torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype()==torch.bfloat16
    net.triton=None
def setup():
    torch.manual_seed(17); torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    return net.build_model(load_weights(ROOT/'MR-TRACE-19k.pt')).cuda()
def normalize(x,method):
    if method=='published':return net.normalize_windows(x)
    lo,med,hi=np.quantile(x,[.25,.5,.75],axis=1,keepdims=True)
    span=hi-lo; diff=x-med.astype(np.float32)
    if method=='eq':
        rms=np.sqrt(np.mean(diff.astype(float)**2,axis=1,keepdims=True))
        scale=np.where(span>0,span/1.349,np.where(rms>0,rms,1.))
    elif method=='nz':
        mag=np.where(diff==0,np.nan,np.abs(diff))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nz=np.nanmedian(mag,axis=1,keepdims=True)
        scale=np.where(span>0,span/1.349,np.where(np.isfinite(nz),nz,1.))
    elif method=='std':
        sd=x.astype(float).std(1,keepdims=True)
        scale=np.where(sd>0,sd,1.)
    else:raise ValueError
    return np.ascontiguousarray(np.clip(diff/scale.astype(np.float32),-30,30))
def batch(m,windows):
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        return m(torch.from_numpy(windows).cuda()).float().cpu().numpy()
configs={'base':('published',1.),'down':('published',1/1024.),'up':('published',1024.),'eq':('eq',1.),'nz':('nz',1.),'std':('std',1.)}
@torch.inference_mode()
def run(m,row):
    t0=time.monotonic()
    x,y=read(row)
    n=len(x)
    z={k:np.empty((6,n)) for k in configs}
    report=[]
    for i,d in enumerate(D):
        v=view(x,d)
        starts=inds(len(v))
        length=min(2048,len(v))
        windows=np.stack([v[s:s+length] for s in starts])
        aligned={k:normalize(windows*c,method) for k,(method,c) in configs.items()}
        for a in ('eq','nz','std'):
            for c in [1/1024.,1024.]:
                alt=normalize(windows*c,a)
                assert np.array_equal(alt,aligned[a])
        # Deduplicate byte-identical normalized windows. Reuse the prediction for identical tensors only.
        ids={};items=[];index={}
        for k,pack in aligned.items():
            loc=[]
            for w in pack:
                h=hashlib.sha256(w.tobytes()).digest()
                if h not in ids:
                    ids[h]=len(items);items.append(w)
                loc.append(ids[h])
            index[k]=loc
        bsz=min(max(1,92//x.shape[1]),12)
        ans=np.concatenate([batch(m,np.stack(items[b:b+bsz])) for b in range(0,len(items),bsz)])
        anchors=np.arange(0,n,d);centers=(anchors+np.minimum(anchors+d,n)-1)*.5
        for k in configs:
            raw=np.zeros(len(v));ct=np.zeros(len(v))
            for j,s in enumerate(starts):
                raw[s:s+length]+=ans[index[k][j]];ct[s:s+length]+=1
            raw/=ct
            if k=='base':ref=raw
            z[k][i]=scoremod._restore(raw,centers,n,d)
            report.append(dict(file=row['file'],d=d,method=k,input_mae=np.abs(aligned[k]-aligned['base']).mean(),
              view_mae=np.abs(raw-ref).mean(),view_p95=np.quantile(np.abs(raw-ref),.95),
              logit_mean=raw.mean(),logit_sd=raw.std(),restore_mae=np.abs(z[k][i]-z['base'][i]).mean()))
    pred={k:scoremod._fuse(a) for k,a in z.items()}
    assert all(np.isfinite(v).all() for v in pred.values())
    key=row['file'][:3]
    np.savez_compressed(f'cases/{key}.npz',fname=row['file'],**pred)
    pd.DataFrame(report).to_csv(f'cases/{key}.csv',index=False)
    print(key,len(x),round(time.monotonic()-t0,1),[(k,round(float(spearmanr(pred['base'],p).statistic),4)) for k,p in pred.items()],flush=True)
if __name__=='__main__':
    Path('cases').mkdir(exist_ok=True)
    m=setup();rows=json.loads((ROOT/'eva.json').read_text())
    ids=[16,116,166,2,1,175,58,171,18,3,156,117,174,177,144,10] if len(sys.argv)==1 else list(map(int,sys.argv[1:]))
    for num in ids:
        row=next(r for r in rows if int(r['file'][:3])==num)
        if not Path(f'cases/{num:03d}.csv').exists():run(m,row)
    print('DONE',torch.cuda.max_memory_reserved()/2**30)
