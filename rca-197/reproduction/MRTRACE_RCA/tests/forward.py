"""All named ablations, same tensor input. No real observation or label needed."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'model')]
import torch,numpy as np
from scipy.special import logsumexp
from app.experiment import PUBLIC,sha,ROOT
from app.plan import JOBS
from app.intervene import variant
from shifted_attention.evaluation.inference import Predictor,normalizer
def check(device='cpu'):
    weights=Path(os.environ.get('MR_TRACE_WEIGHTS', ROOT/'weights/MR-TRACE-19k.pt'))
    if sha(weights)!=PUBLIC:raise ValueError('checkpoint')
    torch.backends.cuda.matmul.allow_tf32=False
    p=Predictor(weights,device)
    gen=np.random.default_rng(125)
    x=gen.normal(size=(41,9)).astype('f');t=np.arange(len(x));s=normalizer(x[:20])
    base=p.window(x,t,s,tasks='rca')['root_logits']
    with torch.inference_mode():
        for k in dict.fromkeys(j.change for j in JOBS.values()):
            with variant(p.model,k) as seq:
                pred=p.window(x,t,s,tasks='rca')['root_logits']
            assert len(seq)==1 and seq[0].shape==(4,9,6)
            z=seq[0].astype(float)
            assert np.isfinite(z).all(),k
            np.testing.assert_allclose(logsumexp(z[3],-1)-np.log(6),pred,atol=6e-6,rtol=0)
            print(k,round(float(abs(pred-base).max()),6),flush=True)
        np.testing.assert_allclose(p.window(x,t,s,tasks='rca')['root_logits'],base,rtol=0,atol=1e-6)
        for rows,channels in ((8,8),(32,51),(61,123)):
            x=gen.normal(size=(rows,channels)).astype('f');t=np.arange(rows);s=normalizer(x)
            for k in ('full','noATF','fineQ','fineKV'):
                with variant(p.model,k) as seq:
                    pred=p.window(x,t,s,tasks='rca')['root_logits']
                assert seq[0].shape==(4,channels,(rows+7)//8)
                np.testing.assert_allclose(logsumexp(seq[0][3].astype(float),-1)-np.log(seq[0].shape[-1]),pred,atol=6e-6,rtol=0)
    print('PASS',device,torch.__version__,'reference restoration and tiled capture')
if __name__=='__main__':check(sys.argv[1] if len(sys.argv)>1 else 'cpu')
