"""Cross-check both short implementations against archive rankings. Exercise the raw model wrapper."""
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'model')]
from app.simple_rca import from_logits,from_tensor,predict
from app.experiment import *
import torch
from shifted_attention.evaluation.inference import Predictor
def main():
    t=dict(np.load(ROOT/'results/wide/events.npz'));keys=t['keys'].tolist();names=['second','midpoint','reference','second_ema','raw']
    cols=[keys.index('polarity/4x8/'+k) for k in ['second/max/avg','top2/max/ema60','lse4/max/ema60','second/max/ema60','raw/max/ema60']]
    with zipfile.ZipFile(RECORD) as z:
        for ix,e in enumerate(roster()):
            d=read(z,e,'polarity');h=int(e['start']-d['bounds'][0,0]);b=d['block'][0,1:4]
            vals=np.stack([from_logits(b,h,name) for name in names])
            ts=from_tensor(torch.from_numpy(b),h).numpy()
            np.testing.assert_allclose(ts,vals[0],rtol=0,atol=1e-12)
            scores,order,pos,_,_=evaluate(vals,e)
            np.testing.assert_array_equal(scores,t['scores'][ix,cols]);np.testing.assert_array_equal(order,t['top'][ix,cols])
            np.testing.assert_array_equal(evaluate(ts[None],e)[1][0],order[0])
    p=Predictor(Path(os.environ.get('MR_TRACE_WEIGHTS', ROOT/'weights/MR-TRACE-19k.pt')),'cpu')
    rng=np.random.default_rng(55);x=rng.normal(size=(221,10)).astype('f');t=np.arange(len(x))
    for sign in [True,False]:
        for skip in [True,False]:
            s=predict(p,x,t,120,169,negative=sign,bypass=skip)
            assert s.shape==(10,) and np.isfinite(s).all()
    print('PASS. 375 NumPy checks, 75 PyTorch top-3 checks, 4 CPU synthetic raw-input passes.')
if __name__=='__main__':main()
