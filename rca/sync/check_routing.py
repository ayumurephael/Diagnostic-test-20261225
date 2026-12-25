"""Routed threshold inspection from a pinned 19k tensor dictionary. No benchmark data."""
from pathlib import Path
import os
import torch, json,sys,hashlib,math
S=Path(__file__).resolve().parent
O=Path(os.getenv('MR_AUDIT_OUT', S/'replay')).expanduser()
O.mkdir(parents=True, exist_ok=True)
if os.getenv('MR_TRACE_REPO'):
    sys.path.insert(0, str(Path(os.environ['MR_TRACE_REPO']).expanduser().resolve()))
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.gw_srsa import GainSRSA
from shifted_attention.gw_mm import solve_mm
torch.set_num_threads(2)
p=Path(os.getenv('MR_TRACE_WEIGHTS', S.parent/'weights'/'MR-TRACE-19k.pt')).expanduser()
assert hashlib.sha256(p.read_bytes()).hexdigest()=='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
net=Predictor(p,'cpu').model
rows=[]
for idx,layer in enumerate(m for m in net.modules() if isinstance(m,GainSRSA)):
    tau=layer.tau_min+torch.nn.functional.softplus(layer.theta.double())
    beta=layer.eta.double().tanh()
    gamma=layer.gamma_floor+torch.nn.functional.softplus(layer.xi.double())
    for i in range(8):
        for j in range(2):
            a,b,g=(float(f[i,j]) for f in (tau,beta,gamma))
            rows.append(dict(layer=idx+1,head=i,slot=j,tau=a,threshold=b,gamma=g,unit_gram_equal_zero_donor_count=math.ceil(g/-b) if b<0 else None))
assert len(rows)==128
def summary(a):
    a=torch.tensor(a,dtype=torch.float64)
    return [round(v,6) for v in a.quantile(torch.tensor([0,.5,1.],dtype=a.dtype)).tolist()]
r={k:summary([row[k] for row in rows]) for k in ['tau','threshold','gamma']}
r['negative_thresholds']=sum(row['threshold']<0 for row in rows)
# The S=0, G=I construction is realizable for 1–31 pairwise orthogonal keys and an extra orthogonal receiver query.
# Verify with the model's three-step MM operator and learned 19k parameters rather than the exact-QP formula.
for n in [1,7,9,15,31]:
    u=torch.tensor([-min(0,r['threshold']) for r in rows],dtype=torch.float64)[:,None,None].expand(-1,1,n)
    gram=torch.eye(n,dtype=u.dtype).expand(len(rows),n,n)
    gamma=torch.tensor([r['gamma'] for r in rows],dtype=u.dtype)[:,None,None]
    pi,null=solve_mm(u,gram,gamma)
    r[f'orthogonal_{n}']={'bound':int((null<1e-10).sum()),'null':summary(null.flatten().tolist())}
print(r)
(O/'routing.json').write_text(json.dumps(dict(summary=r,heads=rows),indent=2)+'\n')
