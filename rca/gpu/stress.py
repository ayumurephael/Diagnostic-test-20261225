"""Stress event boundaries and require at least two full pre-event patches when available."""
from params import *
from shifted_attention.evaluation.inference import Predictor,normalizer,starts
import torch
from history import views
torch.cuda.set_per_process_memory_fraction(7*2**30/torch.cuda.get_device_properties(0).total_memory)
check_weights()
net=Predictor(C,'cuda');m=net.model
w=m.config.patch_width
root=m.root_from_evidence
blocks=[]
def collect(h,e,mask,remat=False):
    z,ok,x=root(h,e,mask,remat,return_blocks=True)
    blocks.append(x[0].cpu().float().numpy())
    return z,ok
m.root_from_evidence=collect
def score(x,t,ref,a,b):
    normal=normalizer(ref if len(ref) else x[max(0,a-512):a])
    def run(u,v):
        blocks.clear()
        pred=net.window(x[u:v],t[u:v],normal,tasks='rca')
        return blocks[0],pred['root_logits']
    h=min(a,b-a,256)
    ext=min(a,max(2*w,h))
    return run(a-ext,a+h)[1]
if __name__=='__main__':
    for i,s,x,t,ref,events in panels():
        for j,e in enumerate(events):
            path=R/'offsets'/f'{i}_{j}.npz'
            with claim(path.with_suffix('.lock')) as acquired:
                if not acquired or path.exists():continue
                a,b=e['start'],e['stop']
                result={}
                if b-a<2*w:result['floor']=score(x,t,ref,a,b)
                if i<3:
                    # Shift the *whole* event, keeping its length. Rerun two model views and the historical comparison.
                    d=min(w,max(1,(b-a)//4))
                    for prefix,dd in [('earlier',-d),('later',d)]:
                        u=a+dd;v=b+dd
                        if u<512 or v>len(x):continue
                        stats=normalizer(ref if len(ref) else x[u-512:u])
                        lim=min(256,v-u)
                        pair=net.window(x[u-lim:u+lim],t[u-lim:u+lim],stats,tasks='rca')
                        hist=views(x,u,v)
                        result.update({prefix+'_pair':pair['root_logits'],prefix+'_level':hist['level'],prefix+'_step':hist['step']})
                        shifted=[]
                        for rel in starts(v-u,512,128):
                            blocks.clear()
                            lo=u+rel;hi=min(lo+512,v)
                            net.window(x[lo:hi],t[lo:hi],stats,tasks='rca')
                            shifted.append(blocks[0])
                        result[prefix+'_block']=np.stack(shifted)
                emit(path,dict(result,sha=H))
                if j%20==0:print(s,j,flush=True)
print('done')
