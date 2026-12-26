"""Validate published event metrics and source-macro summaries using public event metadata."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from rca_data import APP, EVENTS, GROUPS, MET, check

def audit(z,events,grid,arm):
    keys=z['keys'].tolist()
    n=len(keys)
    check(z['events'].tolist()==list(EVENTS) and n==len(set(keys)) and
          all(k.startswith(arm+'/') for k in keys),arm)
    m=z['scores']
    pos=z['rank']
    top=z['top']
    ties=z['ties']
    expect=z['expected_hit_random_tie']
    check(top.shape==m.shape==(75,n,3) and pos.shape==ties.shape==expect.shape==(75,n),arm)
    for i,e in enumerate(events):
        truth=np.isin(e['candidates'],e['targets'])
        c=len(truth)
        check((top[i]>=0).all() and (top[i]<c).all() and
              (np.diff(np.sort(top[i],axis=1),axis=1)>0).all(),(arm,i,'top3'))
        hits=truth[top[i]]
        check((pos[i]>=1).all() and (pos[i]<=c).all() and
              np.array_equal(np.minimum(pos[i],4),np.where(hits.any(1),hits.argmax(1)+1,4)),(arm,i,'rank'))
        metric=100*np.stack((1/pos[i],hits[:,0],hits.sum(1)/truth.sum()),axis=1)
        check(np.allclose(m[i],metric,rtol=0,atol=1e-12),(arm,i,'metrics'))
        unique=ties[i]==1
        check((ties[i]>=1).all() and (ties[i]<=c).all() and
              ((expect[i]>=0)&(expect[i]<=100)).all() and
              np.array_equal(expect[i,unique],m[i,unique,1]),(arm,i,'ties'))
    by=np.stack([a.mean(0) for a in np.split(m,[29,64])],axis=1)
    macro=by.mean(1)
    values=np.column_stack((macro,macro.mean(1),by.reshape(n,9)))
    with grid.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.reader(f)
        check(next(rows)[:4]==['id',*MET],arm)
        for j,(key,row) in enumerate(zip(keys,rows,strict=True)):
            check(key==row[0] and max(abs(a-float(b)) for a,b in zip(values[j],row[1:14],strict=True))<1e-10,
                  (arm,key,'grid'))
    return n

def run(local,app):
    sys.path.insert(0,str(app.resolve()))
    from app.experiment import roster
    events=roster()
    counts={}
    for group in GROUPS[1:]:
        total=0
        paths=sorted((local/'scores'/group).glob('*/events.npz'))
        check(len(paths)==(197 if group=='pilot' else 4),group)
        for f in paths:
            with np.load(f,allow_pickle=False) as z:
                total+=audit(z,events,f.with_name('grid.csv'),f.parent.name)
        counts[group]=dict(arms=len(paths),rows=total,event_rows=total*len(events))
        print(group,counts[group],file=sys.stderr,flush=True)
    print(json.dumps(counts,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('local',type=Path)
    p.add_argument('--app',type=Path,default=APP)
    a=p.parse_args()
    run(a.local,a.app)
