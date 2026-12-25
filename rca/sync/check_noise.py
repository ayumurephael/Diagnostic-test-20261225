"""Negative control. Independent N(0,1) channel inputs, no measured series or labels."""
from pathlib import Path
import os
import torch,json,sys,hashlib,math
S=Path(__file__).resolve().parent
O=Path(os.getenv('MR_AUDIT_OUT', S/'replay')).expanduser()
O.mkdir(parents=True, exist_ok=True)
if os.getenv('MR_TRACE_REPO'):
    sys.path.insert(0, str(Path(os.environ['MR_TRACE_REPO']).expanduser().resolve()))
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.gw_srsa import GainSRSA
torch.set_num_threads(2)
torch.manual_seed(17)
p=Path(os.getenv('MR_TRACE_WEIGHTS', S.parent/'weights'/'MR-TRACE-19k.pt')).expanduser()
assert hashlib.sha256(p.read_bytes()).hexdigest()=='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
m=Predictor(p,'cpu').model
records=[]
def hook(model,args):
    if len(records)%24>=8:
        records.append(None)
        return
    z,_,_,mask=args
    detail=model.route_weights(z,mask)
    null=detail['null']
    pi=detail['weights']
    assert torch.allclose(pi.sum(-1)+null,torch.ones_like(null),atol=2e-6)
    records.append(dict(null=float(null.mean()),nonempty=float((null<1).float().mean()),bound=float((null<1e-6).float().mean()),active=float((pi>0).float().sum(-1).mean()),gain_positive=float((detail['gain']>0).float().sum(-1).mean()/(z.shape[1]-1))))
handles=[layer.register_forward_pre_hook(hook) for layer in m.modules() if isinstance(layer,GainSRSA)]
summary=[]
with torch.no_grad():
    for length in [8,128]:
        raw=torch.randn(3,length,51)
        for n in [8,16,51]:
            records.clear()
            x=raw[:,:,:n]
            m(x,torch.ones_like(x,dtype=torch.bool),torch.arange(length,dtype=torch.float64)[None,:].repeat(3,1),torch.ones(3,n,dtype=torch.bool),tasks='rca')
            assert len(records)==24
            result=dict(length=length,N=n,**{k:sum(v[k] for v in records[:8])/8 for k in records[0]})
            print(result,flush=True)
            result['per_layer']=records[:8]
            summary.append(result)
for handle in handles:handle.remove()
(O/'noise.json').write_text(json.dumps(summary,indent=2)+'\n')
