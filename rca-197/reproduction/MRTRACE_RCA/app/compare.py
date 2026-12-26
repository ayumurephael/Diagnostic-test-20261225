"""Collect comparable experiments only. Never choose a different readout for each arm."""
import argparse
from pathlib import Path
import numpy as np
from .experiment import aggregate,paired,roster,csvout,MET,SOURCES,uid
from .plan import JOBS
PRIMARY=('lse4/max/ema60','second/max/avg','top2/max/ema60','second/max/ema60','raw/max/ema60','raw/max/r1')
def comparisons(name):
    j=JOBS[name];ref='polarity' if j.transform.startswith('neg') else 'pair'
    if name=='pair':yield 'context','base'
    elif name=='polarity':yield 'sign','pair'
    elif name=='base':return
    elif name=='base_neg':yield 'sign','base'
    elif name=='base_neg_noATF':
        yield 'atf','base_neg'
        yield 'sign','base_noATF'
    elif name=='base_noATF':yield 'atf','base'
    elif name=='pair_noATF':
        yield 'atf','pair'
        yield 'context','base_noATF'
    elif name=='polarity_noATF':
        yield 'atf','polarity'
        yield 'sign','pair_noATF'
        yield 'context','base_neg_noATF'
    elif j.stage=='shift_atf':
        yield 'shift_atf',ref+'_noATF'
        yield 'atf_shifted',ref+'_shift'+str(j.shift)
    else:yield j.stage,ref
    if name=='polarity':yield 'context','base_neg'
def generate(files,out):
    ev=roster();lookup={};rows=[];changes=[];skipped=[]
    for file in files:
        with np.load(file,allow_pickle=False) as f:
            assert [uid(e) for e in ev]==f['events'].tolist()
            keys=f['keys'].tolist()
            ix=[i for i,n in enumerate(keys) if n.split('/',1)[-1] in {r+'/'+p for r in ('4x8','full') for p in PRIMARY}]
            arrays=[f[n][:,ix] for n in ('scores','rank','ties','top')]
            for m,i in enumerate(ix):
                job,key=keys[i].split('/',1)
                assert key not in lookup.setdefault(job,{})
                lookup[job][key]=tuple(x[:,m] for x in arrays)
    for name,data in lookup.items():
        for stage,ref in comparisons(name):
            if ref not in lookup:skipped.append([stage,name,ref]);continue
            for key,(a,r,t,h) in data.items():
                if key not in lookup[ref]:continue
                b,s,u,i=lookup[ref][key];d=a-b
                per,macro=aggregate(d[:,None]);absolute=aggregate(a[:,None])[1][0]
                ci=paired(d) if key in ('4x8/lse4/max/ema60','4x8/second/max/avg') else np.full((2,3),'')
                rows.append([stage,name,ref,key,*absolute,*macro[0],*per[0].flat,*ci.flat,int((r<s).sum()),int((r>s).sum()),int((h[:,0]!=i[:,0]).sum()),int((t>1).sum()),int((u>1).sum())])
                for j in np.nonzero((r!=s)|(h!=i).any(1)|(t!=u))[0]:
                    e=ev[j];c=e['candidates']
                    changes.append([stage,name,ref,key,SOURCES[e['i']],e['event'],'|'.join(e['targets']),s[j],r[j],*['|'.join(c[x] for x in y[j]) for y in [i,h]],*d[j]])
    out.mkdir(exist_ok=True,parents=True)
    if not rows:raise ValueError('No matched data. Run anchor,atf and score using pilot or confirm first.')
    csvout(out/'matched.csv',['axis','job','control','readout',*MET,*['d_'+v for v in MET],*['d_'+d+'_'+v for d in SOURCES for v in MET],*['lo_'+v for v in MET],*['hi_'+v for v in MET],'rank_wins','rank_losses','first_changed','ties_job','ties_control'],rows)
    csvout(out/'changed_events.csv',['axis','job','control','readout','source','event','targets','control_rank','job_rank','control_top3','job_top3',*['d_'+v for v in MET]],changes)
    csvout(out/'missing_controls.csv',['axis','job','missing_control'],skipped)
    print(len(rows),'paired comparisons;',len(skipped),'missing controls;',out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?',default=Path('local/scores/pilot'))
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    files=sorted(a.folder.glob('*/events.npz'))
    if (a.folder/'events.npz').exists():files=[a.folder/'events.npz']
    if not files:raise FileNotFoundError('No events.npz in '+str(a.folder))
    generate(files,a.out or a.folder/'paired')
