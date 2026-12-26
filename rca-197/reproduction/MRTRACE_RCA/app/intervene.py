"""Single-worker instrumentation for the exact, pinned 19k model. State is restored on exceptions."""
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
import torch
from previous.single_pass import capture_rounds
from shifted_attention.model import masked_rows
import shifted_attention.gw_srsa as gw
import shifted_attention.acer_slot as slot

@contextmanager
def variant(m,kind):
    recv=m._trace_receiver;orig=slot.slot_attention;solve=gw.solve_mm
    point=m.point_evidence;buf={}
    def receive(state,q0,ctx,mem,ok):
        if kind=='noCarry':return recv(state,q0,ctx,mem*0,ok)
        inj=masked_rows(state+m.acer_out(m.acer_gate(q0).sigmoid()*ctx),ok)
        if kind=='noGRU':return masked_rows(inj+m.acer_ff(m.acer_ffnorm(inj)),ok),mem
        new=masked_rows(m._trace_gru(masked_rows(m.gru_norm(inj),ok),mem),ok)
        return masked_rows(inj+new,ok),new
    def attn(q,k,v,rx,ev,lag,query_start=0,**kw):
        args=dict(query_start=query_start,**kw)
        if kind=='noMessage':return torch.zeros_like(q)
        if kind=='fixedRead':
            if query_start!=0:raise ValueError('Only one query tile supported')
            if 'ctx' not in buf:buf['ctx']=orig(q,k,v,rx,ev,lag,**args)
            return buf['ctx']
        if kind=='uniform':
            y=(v.float()*ev[:,None,:,None]).sum(2)/ev.sum(1)[:,None,None].clamp_min(1)
            return y[:,:,None,None,:].expand_as(q).to(q.dtype)
        if kind in ('noLag','lag50','lag150'):
            return orig(q,k,v,rx,ev,lag*{'noLag':0,'lag50':.5,'lag150':1.5}[kind],**args)
        with torch.autocast(q.device.type,enabled=False):
            if kind=='noCompetition':
                r=lag.shape[-1]//2
                index=(torch.arange(q.shape[-2],device=q.device)[:,None]+query_start-torch.arange(k.shape[-2],device=q.device)).clamp(-r,r)+r
                s=torch.einsum('bhnud,bhvd->bhnuv',q.float(),k.float())*q.shape[-1]**(-.5)+lag.float()[:,index][None,:,None]
                valid=rx[:,None,:,:,None]&ev[:,None,None,None,:]
                w=torch.where(valid.any(-1,keepdim=True),s.masked_fill(~valid,-torch.inf),0.).softmax(-1).masked_fill(~valid,0.)
                return torch.einsum('bhnuv,bhvd->bhnud',w,v.float()).to(q.dtype)
            z=orig(q,k,v,rx,ev,lag,**args)
            lb=slot._tile_terms(q.float(),k.float(),rx,ev,lag.float(),query_start,0)[0]
            share=lb.exp().sum(-1)/ev.sum(-1)[:,None,None,None].clamp_min(1)
            lift=share*rx.sum(1)[:,None,None,:]
            strength=int(kind[4:])/100
            return (z.float()*(1+strength*(2*lift/(1+lift)-1)).unsqueeze(-1)).to(z.dtype)
    def solver(u,gram,gamma,eps=1e-6,**kw):
        if kw.pop('history',False):raise RuntimeError('Only inference supported')
        if kind.startswith('gain'):return solve((u-int(kind[4:])/100).clamp_min(0),gram,gamma,eps,**kw)
        if kind=='strongRedund':return solve(u,gram,2*gamma,eps,**kw)
        if kind=='noRedund':
            # Linear objective at gamma=0. Put unit mass on the largest strictly positive gains.
            take=(u==u.amax(-1,keepdim=True))&(u>0)
            p=take.to(u.dtype)/take.sum(-1,keepdim=True).clamp_min(1)
            return p,(~take.any(-1)).to(u.dtype)
        p=solve(u,gram,gamma,eps,history=True,**kw)[2][int(kind[-1])-1]
        return p,(1-p.sum(-1)).clamp_min(0)
    def alter(full,fine,part):
        if kind=='fineQ' and part=='q' or kind=='fineKV' and part=='kv':return fine
        if kind.startswith(part) or kind.startswith('both'):
            t=int(kind[4:] if kind.startswith('both') else kind[len(part):])/100
            return (fine+t*(full-fine)).to(full.dtype)
        x,y=full.chunk(2,-1);a,b=fine.chunk(2,-1)
        if kind=='noRelation':return torch.cat([x,0*y],dim=-1)
        if kind=='noTemporal':return torch.cat([x*0,y],dim=-1)
        if kind.startswith('rel'):return torch.cat([x,y*(int(kind[3:])/100)],-1)
        if kind=='fineTime':return torch.cat([a,y],-1)
        if kind=='fineRel':return torch.cat([x,b],-1)
        return full
    with ExitStack() as stack:
        features=False
        if kind in ('noCarry','noGRU','noFF'):stack.enter_context(patch.object(m,'_trace_receiver',receive))
        elif kind in ('noMessage','uniform','fixedRead','noLag','lag50','lag150','noCompetition','mass25','mass50','mass100'):
            stack.enter_context(patch.object(slot,'slot_attention',attn))
        elif kind.startswith('route'):
            for j,layer in enumerate(m.blocks):
                if kind=='routeEarly' and j>=len(m.blocks)//2:continue
                if kind=='routeLate' and j<len(m.blocks)//2:continue
                stack.enter_context(layer.channel_attention.register_forward_hook(lambda mod,args,out:torch.zeros_like(out)))
        elif kind.startswith(('gain','mm')) or kind in ('noRedund','strongRedund'):
            stack.enter_context(patch.object(gw,'solve_mm',solver))
        elif kind in ('fineQ','fineKV','noRelation','noTemporal','fineTime','fineRel','q25','q50','q75','kv50','both50','rel25','rel50','rel75'):
            features=True
            def cache(mod,args,out):buf['fine']=args[0][1]
            def compute(h,obs,*args,**kwargs):
                return point(alter(h,buf['fine'],'kv'),obs,*args,**kwargs)
            stack.enter_context(m.atf.register_forward_hook(cache))
            stack.enter_context(patch.object(m,'point_evidence',compute))
        elif kind not in ('noATF','full'):raise KeyError(kind)
        seq=stack.enter_context(capture_rounds(m,bypass=kind=='noATF'))
        if features:
            root=m.root_from_evidence
            def apply(h,e,mask,remat=False):
                return root(alter(h,buf['fine'],'q'),e,mask,remat)
            stack.enter_context(patch.object(m,'root_from_evidence',apply))
        yield seq
