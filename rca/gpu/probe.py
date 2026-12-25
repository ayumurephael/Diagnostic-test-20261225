"""Frozen MR-TRACE diagnostics. Interventions operate on tensors, never on target names."""
from params import *
from shifted_attention.evaluation.inference import Predictor,normalizer,starts
from shifted_attention.model import masked_rows
import shifted_attention.acer_slot as slot
import shifted_attention.multiresolution as multi
from scipy.special import expit,logsumexp
import time,torch,os
check_weights()
torch.cuda.set_per_process_memory_fraction(11*2**30/torch.cuda.get_device_properties(0).total_memory)
torch.backends.cuda.matmul.allow_tf32=False
net=Predictor(C,'cuda');m=net.model;cfg=m.config
assert not m.training and cfg.acer_iterations==3 and cfg.patch_width==8 and cfg.pool_inverse_temperature==1. and cfg.acer_query_tile>=64
print('config',cfg)
root=m.root_from_evidence
recv=m._trace_receiver
attn=slot.slot_attention
stats_fn=multi.statistics
shelf={}
def arr(z):
    return z[0].float().cpu().numpy()
def capture(h,e,mask,remat=False):
    lst=[]; norms=[]
    def observe(state,q0,ctx,mem,ok):
        new,updated=recv(state,q0,ctx,mem,ok)
        lst.append(new)
        msg=m.acer_out(m.acer_gate(q0).sigmoid()*ctx)
        norms.append(torch.stack([x.float().norm(dim=-1) for x in (state,msg,updated,new-state-msg-updated,new-state)],dim=-1))
        return new,updated
    m._trace_receiver=observe
    try: z,ok,block=root(h,e,mask,remat,return_blocks=True)
    finally: m._trace_receiver=recv
    assert h.shape[2]<=64
    n=len(lst)//3; assert n*3==len(lst)
    states=[h]+[torch.cat(lst[i:i+n],1) for i in range(0,3*n,n)]
    seq=[m.root_score(state).squeeze(-1) for state in states]
    assert torch.equal(seq[3][mask],block[mask])
    norm=torch.cat(norms,1).reshape(1,3,*mask.shape[1:],5)
    ratios=norm[0].sum((1,2))
    shelf.update(feature=h,e=e,mask=mask,block=arr(torch.stack(seq,1).masked_fill(~mask[:,None],-torch.inf)),norm=arr(ratios[None]))
    return z,ok
def save_input(mod,args,out):
    shelf['fine']=args[0][1]
def save_obs(h,obs,*args,**kw):
    shelf['obs']=obs
    return point(h,obs,*args,**kw)
point=m.point_evidence
m.atf.register_forward_hook(save_input)
m.point_evidence=save_obs
m.root_from_evidence=capture
def override(key):
    cache=[]
    def alternate(q,k,v,rx,ev,lag,query_start=0,**kw):
        if key=='noLag':return attn(q,k,v,rx,ev,lag*0,query_start=query_start,**kw)
        if key=='noMessage':return torch.zeros_like(q)
        if key=='fixedRead':
            if not cache:cache.append(attn(q,k,v,rx,ev,lag,query_start=query_start,**kw))
            return cache[0]
        if key=='noCompetition':
            with torch.autocast(q.device.type,enabled=False):
                n=q.shape[-2];p=k.shape[-2];r=lag.size(-1)//2
                offset=(torch.arange(query_start,query_start+n,device=q.device)[:,None]-torch.arange(p,device=q.device)).clamp(-r,r)+r
                s=torch.einsum('bhnud,bhvd->bhnuv',q.float(),k.float())*q.size(-1)**-.5+lag[:,offset][None,:,None]
                w=multi.safe_weights(s,rx[:,None,:,:,None]&ev[:,None,None,None,:],-1)
                return torch.einsum('bhnuv,bhvd->bhnud',w,v.float()).to(q.dtype)
        if key=='uniform':
            return ((v.float()*ev[:,None,:,None]).sum(2)/ev.sum(1)[:,None,None].clamp_min(1))[:,:,None,None].expand_as(q).to(q.dtype)
        return attn(q,k,v,rx,ev,lag,query_start=query_start,**kw)
    def alt_recv(state,q0,ctx,mem,ok):
        if key=='noCarry':return recv(state,q0,ctx,mem*0,ok)
        if key=='noGRU':
            inj=masked_rows(state+m.acer_out(m.acer_gate(q0).sigmoid()*ctx),ok)
            return masked_rows(inj+m.acer_ff(m.acer_ffnorm(inj)),ok),mem
        if key=='noFF':
            inj=masked_rows(state+m.acer_out(m.acer_gate(q0).sigmoid()*ctx),ok)
            new=masked_rows(m._trace_gru(masked_rows(m.gru_norm(inj),ok),mem),ok)
            return masked_rows(inj+new,ok),new
        return recv(state,q0,ctx,mem,ok)
    return alternate,alt_recv
def replay(key,h,e,mask):
    slot.slot_attention,m._trace_receiver=override(key)
    try:
        z,ok=root(h,e,mask)
        return arr(z.masked_fill(~ok,-torch.inf))
    finally:
        slot.slot_attention,m._trace_receiver=attn,recv
def strip(z,valid):
    return np.where(valid,z,-np.inf)
@torch.inference_mode()
def infer(x,t,u,v,stats,depth):
    shelf.clear()
    args=(x[u:v],t[u:v],stats)
    out=net.window(*args,tasks='rca')
    block=shelf['block']; z=strip(out['root_logits'],out['root_valid'])
    den=np.isfinite(block).sum(-1).clip(1)
    pooled=logsumexp(block.astype('d'),axis=-1)-np.log(den)
    assert np.allclose(pooled[3],z,atol=5e-6,rtol=0)
    variants={'native':z,**{f'r{r}':pooled[r] for r in range(3)}}
    diag=dict(block=block,norm=shelf['norm'])
    h,e,mask=shelf['feature'],shelf['e'],shelf['mask']
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if depth:
            for key in ('noCarry','noMessage','noGRU','noFF','noLag','noCompetition','fixedRead','uniform'):
                variants[key]=replay(key,h,e,mask)
            x1=shelf['fine'];tem,rel=h.chunk(2,-1)
            for name,feat in [('noATF',x1),('noRelation',torch.cat([tem,rel*0],-1)),('noTemporal',torch.cat([tem*0,rel],-1))]:
                ee=point(feat,shelf['obs'],need_tsad=False)[1]
                variants[name]=replay(name,feat,ee,mask)
                if name=='noATF':
                    variants['fineQ']=replay(name,feat,e,mask)
                    variants['fineKV']=replay(name,h,ee,mask)
            variants['reverseKV']=replay('reverseKV',h,e.flip(1),mask)
        if depth==2:
            # Backbone controls. No learned weights are replaced.
            m.root_from_evidence=root
            try:
                for key in ('noStats','noRouting'):
                    hooks=[]
                    if key=='noStats':multi.statistics=lambda *a: torch.zeros_like(stats_fn(*a))
                    else:hooks=[l.channel_attention.register_forward_hook(lambda mod,a,y:torch.zeros_like(y)) for l in m.blocks]
                    try:
                        alt=net.window(*args,tasks='rca')
                        variants[key]=strip(alt['root_logits'],alt['root_valid'])
                    finally:
                        for hook in hooks:hook.remove()
                        multi.statistics=stats_fn
            finally:m.root_from_evidence=capture
    return variants,diag
def do_one(i,j,x,t,ref,a,b,kind):
    normal=normalizer(ref if len(ref) else x[max(0,a-512):a])
    h=min(256,b-a,a)
    if kind=='base': bounds=[(a+r,min(b,a+r+512)) for r in starts(b-a,512,128)]
    elif kind=='pair':bounds=[(a-h,a+h)]
    elif kind=='before':bounds=[(a-h,a)]
    elif kind=='after':bounds=[(a,a+h)]
    elif kind=='history':bounds=[(a-min(a,256),a+h)]
    elif kind=='local':
        bounds=[(a-h,a+h)]
        normal=normalizer(x[max(0,a-512):a])
    elif kind=='polarity':
        bounds=[(a-h,a+h)]
        x=-x;normal=(-normal[0],normal[1])
    elif kind=='residual':
        bounds=[(a-h,a+h)]
        x=np.diff(x,axis=0,prepend=x[:1])
        normal=normalizer(np.diff(ref,axis=0) if len(ref)>1 else x[max(0,a-512):a])
    depth=(2 if i<3 else 1) if kind=='base' else int(kind=='pair' and i<3)
    result=[infer(x,t,u,v,normal,depth) for u,v in bounds]
    pack={k:np.stack([z[k] for z,d in result]) for k in result[0][0]}
    pack.update({k:np.stack([d[k] for z,d in result]) for k in result[0][1]})
    pack.update(bounds=np.array(bounds),sha=H)
    return pack
if __name__=='__main__':
    data=list(panels())
    jobs=[(i,j,kind) for kind in ('base','pair','before','after','history','local','polarity','residual') for i,s,x,t,ref,rows in data for j,e in enumerate(rows) if i<3 or kind in ('base','pair')]
    if os.getenv('RCA_DIRECT_FIRST') == '1':
        jobs.sort(key=lambda job: job[0]==3)
    for i,j,kind in jobs:
        dest=R/'output'/f'{i}-{j:03d}-{kind}.npz'
        if dest.exists():continue
        with claim(dest.with_suffix('.lock')) as acquired:
            if not acquired or dest.exists():continue
            _,s,x,t,ref,rows=data[i];e=rows[j]
            tic=time.monotonic()
            pack=do_one(i,j,x,t,ref,e['start'],e['stop'],kind)
            drift=0.
            if kind=='base':
                drift=np.max(abs(expit(pack['native'].astype('d')).max(0)-np.asarray(e['scores'])))
                assert drift<1e-6,(s,j,drift)
            emit(dest,{**pack,'drift':drift})
            print(s,j,kind,pack['block'].shape,drift,round(time.monotonic()-tic,4),flush=True)
    print('done')
