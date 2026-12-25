"""Single-event inference without labels. Provide the MR-TRACE Predictor, [T,N] signals,
time[T], and a half-open time-row interval [a,b). Tie-breaking belongs to the benchmark."""
from contextlib import contextmanager
from types import MethodType
import numpy as np
import torch
from history import views
from pooling.rules import evidence as E,scan
from shifted_attention.evaluation.inference import normalizer,starts
from shifted_attention.model import masked_rows
from shifted_attention.acer_slot import slot_attention

def truncated_strip(rounds):
    # Match model._trace_strip, including receiver tiling and FP32 GRU state.
    def forward(self,H,k,v,valid,e_ok,start,backend):
        state=masked_rows(H,valid)
        memory=torch.zeros_like(state,dtype=torch.float64 if H.dtype==torch.float64 else torch.float32)
        cfg=self.config
        for _ in range(rounds):
            q0,q=self._query_heads(state)
            ctx=slot_attention(q,k,v,valid,e_ok,self.acer_lag,query_start=start,backend=backend,key_tile=cfg.acer_key_tile)
            ctx=ctx.permute(0,2,3,1,4).reshape_as(state)
            parts=[]
            for i in range(0,H.shape[1],cfg.acer_channel_tile):
                ix=slice(i,i+cfg.acer_channel_tile)
                parts.append(self._trace_receiver(state[:,ix],q0[:,ix],ctx[:,ix],memory[:,ix],valid[:,ix]))
            state,memory=(torch.cat(vs,1) for vs in zip(*parts))
        return torch.where(valid,self.root_score(state).squeeze(-1),0.)
    return forward

@contextmanager
def trace_blocks(model,depth):
    if model.training or depth not in (1,2,3) or model.config.acer_iterations!=3:
        raise ValueError('Use MR-TRACE 19k, in eval mode, depth 1, 2 or 3.')
    old=model.root_from_evidence
    saved={key:vars(model).get(key) for key in ('root_from_evidence','_trace_strip')}
    stack=[]
    def read(h,e,mask,remat=False):
        z,valid,block=old(h,e,mask,remat,return_blocks=True)
        if not mask.all().item():
            raise ValueError('This diagnostic readout requires at least one observation per channel per patch.')
        stack.append(block[0].double().cpu().numpy())
        return z,valid
    try:
        model.root_from_evidence=read
        if depth!=3:model._trace_strip=MethodType(truncated_strip(depth),model)
        yield stack
    finally:
        for name,orig in saved.items():
            if orig is None:vars(model).pop(name,None)
            else:setattr(model,name,orig)

@torch.inference_mode()
def diagnose(predictor,x,t,a,b,reference=None,*,depth=1,with_history=True):
    """Single worker only. A reference is optional and used solely for model normalization.
    Output scores compare channels; they are not calibrated probabilities."""
    if not 0<=a<b<=len(t)==len(x):raise ValueError('Interval out of range')
    stats=normalizer(reference if reference is not None and len(reference) else x[max(0,a-512):a])
    with trace_blocks(predictor.model,depth) as blocks:
        for rel in starts(b-a,512,128):
            u=a+rel;v=min(u+512,b)
            predictor.window(x[u:v],t[u:v],stats,tasks='rca')
        event_scan=scan(np.stack(blocks))
        out={'scan':event_scan}
        if with_history:
            if a<2:raise ValueError('At least two preceding observations needed. Use with_history=False.')
            h=min(256,b-a,a)
            pair=predictor.window(x[a-h:a+h],t[a-h:a+h],stats,tasks='rca')['root_logits'].astype('d')
            history=views(x,a,b)
            out['pair']=pair
            out['level']=(E(event_scan)+E(pair)+2*E(history['level']))/4
            out['level_step']=(E(event_scan)+E(pair)+E(history['level'])+E(history['step']))/4
    return out
