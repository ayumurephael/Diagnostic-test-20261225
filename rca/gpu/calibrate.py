"""Same-length nonoverlapping reference windows. No benchmark names or candidate statistics in model logic."""
from params import *
from shifted_attention.evaluation.inference import Predictor,normalizer
import torch,hashlib
check_weights()
net=Predictor(C,'cuda')
torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
@torch.inference_mode()
def batch(data,times,stats):
    c,s=stats;ok=np.isfinite(data);v=np.where(ok,np.clip((data-c)/s,-30,30),0.)
    def tensor(x,dtype):return torch.tensor(x,device='cuda',dtype=dtype)
    results=[]
    size=max(1,min(32,32768//np.prod(data.shape[1:])))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for lo in range(0,len(data),size):
            idx=slice(lo,lo+size)
            out=net.model(tensor(v[idx],torch.float32),tensor(ok[idx],torch.bool),tensor(times[idx],torch.float64),
                        torch.ones((len(data[idx]),data.shape[2]),dtype=torch.bool,device='cuda'),tasks='rca')
            results.append(out['root_logits'].float().cpu().numpy())
    return np.concatenate(results)
def measure(x,t,ref,a,b):
    n=min(256,b-a)
    prior=ref if len(ref) else x[max(0,a-512):a]
    norm=normalizer(prior)
    count=min(32,len(prior)//n)
    if count<1:raise RuntimeError('No history available')
    ix=np.linspace(0,len(prior)-n,count).astype(int)
    series=np.stack([x[a:a+n]]+[prior[s:s+n] for s in ix])
    clock=t[a:a+n]-t[a]
    key=hashlib.sha256(series[1:].tobytes()+clock.tobytes()+norm[0].tobytes()+norm[1].tobytes()+str(series.shape).encode()).hexdigest()
    # Cache only a matched background. The observed window is always scored independently.
    p=R/'background'/(key+'.npz')
    if p.exists():
        with np.load(p) as f:control=f['bg']
    else:
        control=batch(series[1:],np.tile(clock,(count,1)),norm)
        emit(p,dict(bg=control))
    pred=net.window(series[0],clock,norm,tasks='rca')['root_logits']
    assert np.isfinite(control).all()
    return dict(bg=control,pred=pred,sha=H)
for i,s,x,t,ref,rows in panels():
    for j,e in enumerate(rows):
        path=R/'cal'/f'{i}_{j}.npz'
        with claim(path.with_suffix('.lock')) as acquired:
            if not acquired or path.exists():continue
            emit(path,measure(x,t,ref,e['start'],e['stop']))
            if j%20==0:print(s,j,flush=True)
print('done')
