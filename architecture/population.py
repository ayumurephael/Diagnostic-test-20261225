"""No fitting. Native vs aligned logits on exact MR-TRACE archive. Labels only for diagnostics."""
import sys,json,os,csv
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
R=ROOT.parent
M=R/'2026-12-21-mr-trace-zs'
S=R/'2026-12-19-tsb-adaptation'
F=Path(os.getenv("SELF_REFERENCE",r"D:\桌面\SSTER 改进\各倍率校准改进\MR-TRACE-adaptive-calibration"))
G=R/'2026-12-18-gw19-publication/EXP_GW_SRSA_261218/results'
E=R/'2026-12-11-srsa-card-multiscale-handoff/package/reference/evidence'
sys.path[:0]=[str(F),str(M),str(S)]
import archive,grid,calibrate
from vusgrid import grade_many
index=json.load(open(G/'logits/index.json'))
ev=archive.ranges((E/'controlled/event_duration_per_event.csv').read_bytes(),'stop')
assert ev==archive.ranges((E/'views/event-phase-scores.csv').read_bytes(),'end_exclusive')
rows=list(csv.DictReader(open(M/'expected.csv')))
D=grid.SCALES
def get(f):
    n=index[f['sha']]['rows']
    y=np.zeros(n,dtype=bool)
    for a,b in ev[f['file']]:y[a:b]=True
    raw=archive.level(G/'logits'/(f['sha']+'.xz'),index[f['sha']])
    z=[raw['z'+str(d)] for d in D]
    return y,z
def job(f):
    y,z=get(f);n=len(y)
    levels=np.stack([np.repeat(v,d)[:n] for d,v in zip(D,z)])
    restored=np.stack([grid._restore(v,n,d) for d,v in zip(D,z)])
    selfscore=calibrate.predict(restored)
    out={}
    def sp(x):return np.logaddexp(0,x)
    grade={'native':levels[0],'no_max':sp(levels).mean(0),'max':sp(restored).mean(0),'self':selfscore}
    grade.update({'d'+str(d):a for d,a in zip(D,levels)})
    grade.update({'m'+str(d):a for d,a in zip(D,restored)})
    out.update(grade_many(y,grade,int(f['period'])))
    assert abs(float(f['self'])-out['self'])<1e-10
    for group,ok in [('bg',~y),('pos',y),('all',slice(None))]:
        for key,a in [('pre',levels),('max',restored)]:
            allz=a[:,ok]
            mu=allz.mean(1)
            p99=np.quantile(allz,.99,axis=1)
            prefix=key+'_'+group+'_'
            out[prefix+'range']=np.ptp(mu)
            out[prefix+'range99']=np.ptp(p99)
            out[prefix+'sd']=np.std(mu)
            out[prefix+'maxidx']=D[mu.argmax()]
            for i,d in enumerate(D):
                s=allz[i]
                for stat,val in [('mu',mu[i]),('q99',p99[i]),('scale',s.std()),('high',(s>0).mean()),('hi1',(s>1).mean())]:
                    out[prefix+stat+str(d)]=val
    # Interior normal points remote from any annotated event by >= 7*32. 
    near=np.cumsum(np.r_[0,y.astype('i')])
    i=np.arange(n)
    null=(near[np.minimum(i+225,n)]-near[np.maximum(0,i-224)])==0
    out['away']=int(null.sum())
    for tag,x in [('raw',levels),('post',restored)]:
        if null.any():
            out['away_'+tag+'_range']=np.ptp(x[:,null].mean(1))
            out['away_'+tag+'_q99']=np.ptp(np.quantile(x[:,null],.99,axis=1))
    out['T']=n
    out['unrounded']=float((restored<levels-1e-11).sum())
    out['changes']=float((restored[1:]>levels[1:]).mean())
    out['pos_rate']=y.mean()
    return f['sha'],out
if __name__=='__main__':
    unique={r['sha']:r for r in rows}
    with ProcessPoolExecutor(3) as ex:
        scored=dict(ex.map(job,unique.values()))
    a=pd.DataFrame([dict(source=r['file'].split('_')[1],**{**r,**scored[r['sha']]}) for r in rows])
    a.to_csv(ROOT/'population.csv',index=False)
    print(a[['native','no_max','max','self','pre_bg_range','max_bg_range','pre_bg_range99','max_bg_range99','away_raw_range','away_post_range','changes']].agg(['mean','median']).T)
    print('file range>1 before',sum(a.pre_bg_range>1),'after',sum(a.max_bg_range>1))
