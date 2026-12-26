"""Inference for the short list. Importable from the package root. No benchmark labels."""
from .readout import simple
def from_logits(z,h,version='second'):
    """3 x channels x patches, h raw input rows preceding onset. Scores are for ranking."""
    method,rule={'second':('second','avg'),'midpoint':('top2','ema60'),'reference':('lse4','ema60'),
                 'second_ema':('second','ema60'),'raw':('raw','ema60')}[version]
    return simple(z,h,method=method,rule=rule)
def from_tensor(z,h):
    """Torch only. Input is [3,C,P]. Output [C]. Same averaging order as the benchmark."""
    if z.ndim!=3 or z.shape[0]!=3 or z.shape[1]<2:raise ValueError('Expected 3 × C × P')
    b=h//8
    t=z[:,:,max(0,b-4):b+8].double()
    if not t.isfinite().all().item():raise ValueError('Missing patch scores')
    second=t.topk(2,dim=1).values[:,1:2,:]
    return ((t-second).amax(-1)*(1.0/3)).sum(0)
def predict(predictor,x,t,a,b,ref=None,version='second',*,negative=True,bypass=False):
    """Raw observations x[T,C] and timestamps t[T], event [a,b). Independent Predictor per worker.
    negative=False and bypass=True are optional diagnostic interventions.
    """
    import torch
    from previous.single_pass import capture_rounds
    from shifted_attention.evaluation.inference import normalizer
    if not (0<a<b<=len(t)==len(x)):raise ValueError('Need a valid event and prehistory')
    h=min(256,a,b-a)
    stats=normalizer(ref if ref is not None and len(ref) else x[max(0,a-512):a])
    w=x[a-h:a+h]
    if negative:w=-w;stats=(-stats[0],stats[1])
    with torch.inference_mode(),capture_rounds(predictor.model,bypass=bypass) as seq:
        predictor.window(w,t[a-h:a+h],stats,tasks='rca')
    if len(seq)!=1:raise ValueError('Unexpected RCA pass count')
    return from_logits(seq[0][1:4],h,version)
