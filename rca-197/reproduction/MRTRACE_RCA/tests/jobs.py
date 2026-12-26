"""End-to-end job execution with synthetic measurements and the actual model. Never evaluate synthetic results as benchmark scores."""
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'model')]
from app.experiment import *
from app.plan import *
from app.collect import run_one,save
from shifted_attention.evaluation.inference import Predictor
import torch

def main(device='cpu'):
    path=Path(os.environ.get('MR_TRACE_WEIGHTS', ROOT/'weights/MR-TRACE-19k.pt'))
    assert sha(path)==PUBLIC
    torch.backends.cuda.matmul.allow_tf32=False
    pred=Predictor(path,device)
    rng=np.random.default_rng(19)
    x=rng.normal(size=(700,8)).astype('f');t=np.arange(len(x));ref=x[:256]
    for ix,j in enumerate(JOBS.values()):
        d=run_one(pred,j,x,t,ref,544,568)
        z=getz(d);assert z.shape[2]==8
        spec=grid('pilot',j.window in ('base','pastOnly'))
        values=vectors(z,int(d['anchor']-d['bounds'][0,0]),spec)
        assert values.shape==(len(spec),8) and np.isfinite(values).all()
        if ix%20==0:print('OK through',ix+1,j.name,flush=True)
    print('PASS',len(JOBS),'jobs, synthetic values only.',flush=True)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'cpu')
