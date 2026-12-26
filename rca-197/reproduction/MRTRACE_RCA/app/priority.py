"""Rebuild short-list pair and event tables from a wide CPU run."""
import argparse
from pathlib import Path
import numpy as np
from .experiment import aggregate,paired,roster,csvout,MET,SOURCES,uid
def write(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(folder/'events.npz',allow_pickle=False) as pack:f=dict(pack)
    k=f['keys'].tolist();s=f['scores']
    a='polarity/4x8/'
    ids=[a+i+'/max/'+w for i in ['lse4','top2','second','raw','mean','median','max','loo'] for w in ('ema60','avg')]
    g,m=aggregate(s);l=k.index(ids[0]);rows=[];ev=roster()
    assert [uid(e) for e in ev]==f['events'].tolist()
    for z in ids:
        j=k.index(z);delta=s[:,j]-s[:,l];ci=paired(delta)
        rows.append([z,*m[j],*g[j].flat,*(m[j]-m[l]),*ci.flat,int((f['ties'][:,j]>1).sum()),int((f['rank'][:,j]==1).sum()),int((f['top'][:,j,0]==f['top'][:,l,0]).sum())])
    csvout(out/'priority_pairs.csv',['rule',*MET,*[d+'_'+v for d in SOURCES for v in MET],*['d_'+v for v in MET],*['lo_'+v for v in MET],*['hi_'+v for v in MET],'tied_first','hits','same_first_as_ref'],rows)
    t=k.index(a+'second/max/avg')
    csvout(out/'priority_events.csv',['source','event','truth','old_top1','new_top1','old_rank','new_rank','old_top3','new_top3',*['d_'+v for v in MET]],([SOURCES[e['i']],e['event'],'|'.join(e['targets']),*[e['candidates'][f['top'][x,b,0]] for b in (l,t)],*[f['rank'][x,b] for b in (l,t)],*['|'.join(e['candidates'][y] for y in f['top'][x,b]) for b in (l,t)],*(s[x,t]-s[x,l])] for x,e in enumerate(ev)))
    print('Wrote priority_pairs.csv, priority_events.csv under',out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('wide',type=Path,nargs='?',default=Path('results/wide'))
    p.add_argument('--out',type=Path,default=Path('local'))
    args=p.parse_args();write(args.wide,args.out)
