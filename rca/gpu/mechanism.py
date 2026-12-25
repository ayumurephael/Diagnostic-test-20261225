"""Preserve channel-competition mass, inspect read trajectories and truncate GW's distinct MM solver."""
from probe import *
import shifted_attention.gw_srsa as gw
from torch.nn import functional as F
solve=gw.solve_mm
routes=[]; reads=[]; alphas=[]
def mm(u,g,gamma,eps,history=False):
    pi,null,seq=solve(u,g,gamma,eps,history=True)
    routes.append(torch.stack([null.mean(),(pi>0).sum(-1).float().mean(),(seq[0]-seq[-1]).abs().sum(-1).mean()]))
    return pi,null
def first(u,g,gamma,eps,history=False):
    p=solve(u,g,gamma,eps,history=True)[2][0]
    return p,(1-p.sum(-1)).clamp_min(0.)
def gate(mod,args,out):
    vals,ok,z=out
    alphas.append(multi.safe_weights(z.float(),ok,-1).mean((0,1,2)))
def slot_control(kind):
    def compute(q,k,v,rx,ev,lag,query_start=0,**kw):
        z=attn(q,k,v,rx,ev,lag,query_start=query_start,**kw)
        with torch.autocast('cuda',enabled=False):
            lb,ell,valid,_=slot._tile_terms(q.float(),k.float(),rx,ev,lag.float(),query_start,0)
            beta=lb.exp()
            share=beta.sum(-1)/ev.sum(-1)[:,None,None,None].clamp_min(1)
            lift=share*rx.sum(1)[:,None,None,:]
            if kind=='mass':
                return (z.float()*(2*lift/(1+lift)).unsqueeze(-1)).to(z.dtype)
            att=multi.safe_weights(ell,valid,-1)
            ent=-(att*torch.log(att.clamp_min(1e-30))).sum(-1)
            reads.append((lift.mean(1),z.float(),ent.mean(),(lift-1).abs().mean()))
            return z
    return compute
@torch.inference_mode()
def inspect(args):
    reads.clear();routes.clear();alphas.clear()
    slot.slot_attention=slot_control('normal')
    gw.solve_mm=mm
    pred=net.window(*args,tasks='rca')['root_logits']
    slot.slot_attention=attn
    assert len(reads)==3 and len(routes)==24 and len(alphas)==6
    gate=torch.cat(alphas)
    routing=torch.stack(routes).reshape(3,8,3)
    h,e,mask=shelf['feature'],shelf['e'],shelf['mask']
    with torch.autocast('cuda',dtype=torch.bfloat16):
        slot.slot_attention=slot_control('mass')
        try:mass=arr(root(h,e,mask)[0])
        finally:slot.slot_attention=attn
    gw.solve_mm=first
    try: trunc=net.window(*args,tasks='rca')['root_logits']
    finally:gw.solve_mm=solve
    ctx=torch.stack([r[1] for r in reads])
    change=((ctx[1:]-ctx[:-1]).flatten(1).norm(dim=1)/ctx[:-1].flatten(1).norm(dim=1).clamp_min(1e-9))
    cos=F.cosine_similarity(ctx[1:].flatten(1),ctx[:-1].flatten(1))
    return dict(native=pred,mass=mass,mm1=trunc,
        broadcast=arr(torch.stack([v[0] for v in reads],1)),
        router=routing.cpu().numpy(),gate=gate.cpu().numpy(),change=change.cpu().numpy(),cos=cos.cpu().numpy(),
        ent=torch.stack([r[2] for r in reads]).cpu().numpy(),
        lift_deviation=torch.stack([r[3] for r in reads]).cpu().numpy())
for layer in m.atf.layers:
    for gates in layer.values():
        for g in gates:g.register_forward_hook(gate)
m.root_from_evidence=root
for i,s,x,t,ref,rows in panels():
    if i==3:break
    for j,e in enumerate(rows):
        for kind in ('pair','after'):
            path=R/'mech'/f'{i}_{j}_{kind}.npz'
            with claim(path.with_suffix('.lock')) as yes:
                if path.exists() or not yes:continue
                a,b=e['start'],e['stop']; l=min(a,256,b-a)
                stats=normalizer(ref if len(ref) else x[max(0,a-512):a])
                u=a-l if kind=='pair' else a
                m.root_from_evidence=capture
                result=inspect((x[u:a+l],t[u:a+l],stats))
                result['sha']=H
                emit(path,result)
                print(s,j,kind,flush=True)
print('done')
