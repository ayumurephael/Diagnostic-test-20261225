"""MR-TRACE 19k. Simple model-only RCA. NumPy readout and optional raw-input wrapper.
The wrapper requires the model repo, torch, and an initialized Predictor. No labels,
source name or candidate IDs enter the readout. Use a separate Predictor per worker.
"""
from contextlib import contextmanager
import numpy as np
from scipy.special import log_softmax

def score(logits, h, *, rule='ema'):
    """Use 3 x candidates x patches logits for one equal-context input.
    The 'ema', 'dynamic', 'round1' and 'recall' rules expect reversed input.
    'original', 'simple', 'simple2' expect the ordinary sign. h counts rows per side.
    Returns candidate scores, three per-round candidate vectors and coefficients.
    """
    z=np.asarray(logits,dtype=np.float64)
    if z.ndim!=3 or z.shape[0]!=3 or z.shape[1]<2 or h<1 or z.shape[-1]!=(2*h+7)//8:
        raise ValueError('Expected three rounds for 2h rows at patch width 8.')
    if not np.isfinite(z).all():raise ValueError('Each candidate must be observed in every patch.')
    if rule in ('ema','round1','dynamic','recall'):
        b=h//8
        z=z[:,:,max(0,b-4):min(z.shape[-1],b+8)]
    elif rule not in ('original','simple','simple2'):
        raise ValueError(rule)
    if rule in ('ema','round1','dynamic','original'):
        # Relative logit. Each patch competes over the candidate axis.
        z=log_softmax(4*z,axis=1)/4
    q=z.max(axis=2)
    if rule=='simple':
        w=np.array([16,4,1])/21
        final=(z*w[:,None,None]).sum(0).max(1)
    elif rule=='simple2':
        w=np.array([0,1,0]);final=q[1]
    elif rule in ('round1','recall'):
        w=np.array([1,0,0]);final=q[0]
    elif rule=='dynamic':
        s=np.sort(q,axis=1)
        lead=s[:,-1]-s[:,-2]
        c=lead/(lead+np.std(q,axis=1)+1e-12)
        w=(1+c)*np.array([4,2,1])
        w=w/w.sum()
        final=w@q
    else:
        a=0.7 if rule=='original' else 0.6
        w=np.array([a,(1-a)*a,(1-a)**2])
        final=a*q[0]+(1-a)*(a*q[1]+(1-a)*q[2])
    return final,q,w

@contextmanager
def capture_rounds(model,bypass=False):
    """MR-TRACE 72e0d4c: collect tiled receiver states using the same scoring head."""
    import torch
    old=model.root_from_evidence
    receiver=model._trace_receiver
    cfg=model.config
    if model.training or cfg.acer_iterations!=3 or cfg.patch_width!=8 or cfg.acer_query_tile<64:
        raise ValueError('Expected MR-TRACE 19k, eval mode, width 8, three rounds and >=64 query tile.')
    saved={k:vars(model).get(k) for k in ('root_from_evidence','_trace_receiver')}
    mode=model.atf.mode;result=[]
    def read(h,e,mask,remat=False):
        if not mask.all().item() or h.shape[0]!=1 or h.shape[2]>64:
            raise ValueError('Expected one window with at most 64 fully observed patch positions.')
        hist=[]
        def record(*args,**kwargs):
            updated,mem=receiver(*args,**kwargs)
            hist.append(updated)
            return updated,mem
        model._trace_receiver=record
        try:z,ok,blocks=old(h,e,mask,remat,return_blocks=True)
        finally:model._trace_receiver=receiver
        n=len(hist)//3
        if n==0 or n*3!=len(hist):raise RuntimeError('Unexpected iteration structure')
        seq=[h]+[torch.cat(hist[k:k+n],dim=1) for k in range(0,3*n,n)]
        raw=torch.stack([model.root_score(s).squeeze(-1) for s in seq],dim=1)
        if not torch.equal(raw[:,3],blocks):raise RuntimeError('Native readout disagrees with captured last round')
        result.append(raw[0].float().cpu().numpy())
        return z,ok
    try:
        if bypass:model.atf.mode='none'
        model.root_from_evidence=read
        yield result
    finally:
        model.atf.mode=mode
        for k,v in saved.items():
            if v is None:vars(model).pop(k,None)
            else:setattr(model,k,v)

def predict(predictor,x,time,start,stop,ref=None,*,rule='ema'):
    """One forward pass through a frozen Predictor. [start,stop) is in row indices."""
    import torch
    from shifted_attention.evaluation.inference import normalizer
    if not (0<start<stop<=len(x)==len(time)):raise ValueError('Missing history or invalid interval')
    h=min(start,stop-start,256)
    stats=normalizer(ref if ref is not None and len(ref) else x[max(0,start-512):start])
    u,v=start-h,start+h
    w=x[u:v]
    if rule in ('ema','dynamic','round1','recall'):
        w=-w;stats=(-stats[0],stats[1])
    with torch.inference_mode(),capture_rounds(predictor.model) as blocks:
        predictor.window(w,time[u:v],stats,tasks='rca')
    if len(blocks)!=1:raise RuntimeError('Expected a single RCA window')
    return score(blocks[0][1:],h,rule=rule)[0]
