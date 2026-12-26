"""Within-source diagnostic strata and changes from round 1 to round 3, for preselected methods only."""
import argparse
from pathlib import Path
import numpy as np
from .experiment import roster,uid,SOURCES,MET,csvout
from .compare import PRIMARY
def make(folder,out):
    cases=roster();out.mkdir(parents=True,exist_ok=True)
    files=sorted(folder.glob('*/events.npz'))
    if (folder/'events.npz').exists():files=[folder/'events.npz']
    if not files:raise ValueError('No job results here')
    subsets=[]
    for i,s in enumerate(SOURCES):
        for n in ['all','single','multi','short','long']:
            idx=[j for j,e in enumerate(cases) if e['i']==i and dict(all=True,single=len(e['targets'])==1,multi=len(e['targets'])>1,
                short=e['stop']-e['start']<=256,long=e['stop']-e['start']>256)[n]]
            if idx:subsets.append((s,n,idx))
    sub=[];flow=[];drops=[]
    for fn in files:
        with np.load(fn,allow_pickle=False) as p:
            assert p['events'].tolist()==[uid(e) for e in cases]
            keys=p['keys'].tolist();v=p['scores'];ties=p['ties'];rh=v[:,:,1]>0
        keys2={n:i for i,n in enumerate(keys)}
        for key,j in keys2.items():
            job,r,m,t,w=key.split('/')
            if r not in ('4x8','full') or t!='max':continue
            if m+'/max/'+w in PRIMARY:
                for s,n,idx in subsets:
                    sub.append([key,s,n,len(idx),*v[idx,j].mean(0),int((ties[idx,j]>1).sum())])
                if r=='4x8' and m=='second' and w=='avg':
                    k=keys2[job+'/4x8/lse4/max/ema60'];delta=v[:,j]-v[:,k]
                    g=np.split(delta,[29,64]);mu=np.mean([a.mean(0) for a in g],0)
                    for ix,e in enumerate(cases):
                        a=g[e['i']]
                        part=(mu+(a.mean(0)-delta[ix])/(3*(len(a)-1)))
                        drops.append([job,SOURCES[e['i']],e['event'],*part])
            if m in ('raw','lse4','second','top2') and w=='r1':
                u=key[:-1]
                if u+'2' not in keys2 or u+'3' not in keys2:continue
                ix=[j,keys2[u+'2'],keys2[u+'3']]
                paths=rh[:,ix].astype(int)@np.array([4,2,1])
                for s,n,idx in subsets:
                    if n!='all':continue
                    c=np.bincount(paths[idx],minlength=8)
                    flow.append([u[:-2],s,len(idx),*c,int(c[1]+c[3]),int(c[4]+c[6]),int(c[5])])
    csvout(out/'strata.csv',['id','source','subset','n',*MET,'tied_first'],sub)
    csvout(out/'round_paths.csv',['setting','source','n',*[format(z,'03b') for z in range(8)],'wrong1_correct3','correct1_wrong3','correct1_wrong2_correct3'],flow)
    csvout(out/'omit_one.csv',['job','omitted_source','omitted_event',*['d_'+m for m in MET]],drops)
    print('Strata',len(sub),'round tables',len(flow),'leave-one-event comparisons',len(drops))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?',default=Path('local/scores/pilot'))
    p.add_argument('--out',type=Path)
    a=p.parse_args();make(a.folder,a.out or a.folder/'paired')
