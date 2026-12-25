"""Replay true early exit against the independent full-run intermediate states."""
from params import *
from frozen_inference import diagnose
from shifted_attention.evaluation.inference import Predictor
from pooling.rules import scan,evidence as E
import torch
torch.cuda.set_per_process_memory_fraction(7*2**30/torch.cuda.get_device_properties(0).total_memory)
check_weights()
net=Predictor(C,'cuda')
hist=read('history.json')
checks=[]
for i,s,x,t,ref,rows in panels():
    # Vary channel count, number of patches and overlap, without using labels or rankings.
    for j in sorted(set([0,len(rows)//2,len(rows)-1])):
        e=rows[j]
        for depth in [1,3]:
            out=diagnose(net,x,t,e['start'],e['stop'],ref,depth=depth)
            with np.load(f'output/{i}-{j:03d}-base.npz') as f:
                sc=scan(f['block'][:,depth].astype('d'))
            with np.load(f'output/{i}-{j:03d}-pair.npz') as f:
                p=f['r1' if depth==1 else 'native'][0].astype('d')
            h=hist[f'{i}_{j}']['center']
            expected=(E(sc)+E(p)+E(np.asarray(h['level']))+E(np.asarray(h['step'])))/4
            diff=float(abs(expected-out['level_step']).max())
            error=float(abs(sc-out['scan']).max())
            assert diff<1e-8 and error<1e-8,(s,j,diff,error)
            checks.append([i,j,depth,diff,error])
            print(checks[-1])
emit('depth_check.json',checks)
