"""Offline frozen 19k MR-TRACE mechanism checks on synthetic tensors. No data labels or tuning."""
from pathlib import Path
import os
import sys, json, hashlib
import torch
S=Path(__file__).resolve().parent
O=Path(os.getenv('MR_AUDIT_OUT', S/'replay')).expanduser()
O.mkdir(parents=True, exist_ok=True)
if os.getenv('MR_TRACE_REPO'):
    sys.path.insert(0, str(Path(os.environ['MR_TRACE_REPO']).expanduser().resolve()))
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.acer_slot import slot_reference
import shifted_attention.acer_slot as slot
from shifted_attention.gw_srsa import affinities
from shifted_attention.gw_mm import solve_mm
from shifted_attention.model import masked_logmeanexp
torch.set_num_threads(2)
torch.manual_seed(17)
C=Path(os.getenv('MR_TRACE_WEIGHTS', S.parent/'weights'/'MR-TRACE-19k.pt')).expanduser()
sha=hashlib.sha256(C.read_bytes()).hexdigest()
assert sha=='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
net=Predictor(C,'cpu')
m=net.model
orig=slot.slot_attention
@torch.no_grad()
def support(length,visible=None):
    x=torch.randn(1,length,5)
    mask=torch.ones_like(x,dtype=torch.bool)
    if visible is not None:
        mask[:,visible:]=False
    args=(x,mask,torch.arange(length,dtype=torch.float64)[None,:],torch.ones(1,5,dtype=torch.bool))
    contexts=[]
    ctx_gap=[]
    jac=[]
    def probe(q,k,v,rx,ev,lag,query_start=0,**kw):
        out=orig(q,k,v,rx,ev,lag,query_start=query_start,**kw)
        shared=v[:,:,ev[0]].mean(2,keepdim=True)[:,:,None].expand_as(out)
        contexts.append(out.detach())
        ctx_gap.append(float((out-shared).permute(0,2,3,1,4)[rx].abs().max()))
        with torch.enable_grad():
            inputs=[value.detach().double().requires_grad_(True) for value in (q,k,v,lag)]
            ref=slot_reference(*inputs[:3],rx,ev,inputs[3],query_start=query_start)
            grads=torch.autograd.grad(ref,inputs,torch.randn_like(ref))
            jac.append({name:float(g.norm()) for name,g in zip(('Q','K','V','lag'),grads)})
        return out
    try:
        slot.slot_attention=probe
        actual=m(*args,tasks='rca')['root_logits']
        assert len(contexts)==3
        def fixed(q,k,v,rx,ev,*rest,**kw):
            return (v[:,:,ev[0]].mean(2,keepdim=True)[:,:,None].expand_as(q)*rx[:,None,:,:,None]).contiguous()
        slot.slot_attention=fixed
        forced=m(*args,tasks='rca')['root_logits']
    finally:slot.slot_attention=orig
    err=float((forced-actual).abs().max())
    if (visible or length)<=8:
        assert err==0 and all(d[k]==0 for d in jac for k in ('Q','K','lag')) and all(d['V']>0 for d in jac)
    return {'length':length,'measured_rows':visible or length,'max_abs_ctx_per_iteration_vs_shared':ctx_gap,'max_abs_delta_root_logit':err,'max_minus_min_channel_logit':float(actual.max()-actual.min()),'VJP_L2_per_iteration':jac}
tests=[support(1),support(8),support(64,8),support(9),support(16),support(64)]
# Direct, unit-normalized route inputs: receiver at p0, donor at p1, no shared visibility.
q=torch.zeros(1,1,1,2,2,2,dtype=torch.float64)
q[0,0,0,0,0,0]=q[0,0,0,1,1,0]=1
vis=torch.tensor([[[True,False],[False,True]]])
s,g,count=affinities(q,q,vis,torch.ones(1,1,dtype=q.dtype),1e-6,(2,2,2))
u=torch.relu(s+0.2).masked_fill(count==0,0.)
pi,null=solve_mm(u,g,torch.ones(1,1,1,1,1,dtype=q.dtype))
assert not count.any() and not pi.any() and torch.all(null==1)
# Pooled evidence sensitivity, fixed local logit contrast and exact BCE gradients.
mil=[]
for n in [1,2,8,64,256,1024]:
    z=torch.full((1,n),-4.,dtype=torch.float64);z[0,0]=2.;z.requires_grad_(True)
    y,_=masked_logmeanexp(z,torch.ones_like(z,dtype=torch.bool))
    w,=torch.autograd.grad(y,z)
    assert torch.allclose(w,z.softmax(-1))
    mil.append({'n':n,'r':y.item(),'p':y.sigmoid().item(),'peak_share':w[0,0].item()})
out={'weights_sha256':sha,'seed':17,'torch':torch.__version__,'frozen_19k_cpu':tests,'disjoint_GW':{'q0_k1_cosine':1.,'route_mass':pi.sum().item(),'null_mass_min':null.min().item()},'toy_LME':mil}
(O/'support.json').write_text(json.dumps(out,indent=2)+'\n')
for row in tests:print(row['length'],row['measured_rows'],row['max_abs_delta_root_logit'],row['max_minus_min_channel_logit'],row['VJP_L2_per_iteration'][0])
print(mil)
