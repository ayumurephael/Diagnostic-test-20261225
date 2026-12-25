"""Replay prior local score arrays, with no access to test observations. Diagnostic only."""
from pathlib import Path
import os
import numpy as np, json, hashlib, csv, zipfile, io
from scipy.special import expit,logsumexp
S=Path(__file__).resolve().parent
O=Path(os.getenv('MR_AUDIT_OUT', S/'replay')).expanduser()
O.mkdir(parents=True, exist_ok=True)
A=Path(os.getenv('MR_TRACE_ARCHIVE', S.parent.parent/'EXP_GW_SRSA_261218')).expanduser()
def read(name):return json.loads((A/name).read_bytes())
report=read('rca/report.json')
assert report['sha']=='6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9'
roster=read('rca/roster.json')
out=[]
def stat(s,t,n,a,length,rank,ties=None):
    return dict(panel=s,targets=t,channels=n,input_length=length,one_patch=int(length<=8),reciprocal=1/rank,top1=int(rank==1),first_rank=rank,top_tie=int((a==a.max()).sum()>1),some_tie=int(len(set(a))!=n))
with zipfile.ZipFile(A/'results/rca/blocks.zip') as z, np.load(A/'rca/rankings.npz',allow_pickle=False) as ledger:
    for e in report['events']:
        i,j=e['i'],e['j']
        r=roster[i][j]
        name=['MSDS-direct','SWaT','WADI.A2'][i]
        targets=r['targets']
        assert e['event']==r['event']
        ids=r['candidates']
        a=ledger[f'{i}_{j}_orig']
        tie=[hashlib.sha256(f"{r['release']}|{r['recording']}|{key}".encode()).hexdigest() for key in ids]
        y=np.isin(ids,targets)
        def ranks(q):return np.flatnonzero(y[np.lexsort((tie,-q))])+1
        with np.load(io.BytesIO(z.read(f'blocks/base-{i}-{j:02d}.npz')),allow_pickle=False) as d:
            assert str(d['sha'])==report['sha']
            b=d['block'].astype(float)
            m=np.isfinite(b)
            pooled=logsumexp(b,axis=-1)-np.log(m.sum(-1).clip(min=1))
            np.testing.assert_allclose(expit(pooled).max(0),a,atol=1e-6,rtol=0)
        rank=ranks(a)
        assert rank[0]==e['ranks']['orig']
        peak=ranks(b.max(axis=(0,2)))
        assert peak[0]==e['ranks']['peak']
        row=stat(name,len(targets),len(ids),a,e['n'],int(rank[0]))
        assert (m.sum(-1)==m.sum(-1)[0,0]).all(),(i,j)
        row.update(windows=len(b),equal_n=int((np.ptp(m.sum(-1),axis=1)==0).all()),one_ev=int((m.any(1).sum(-1)==1).all()),peak_rank=int(peak[0]),recall=float(np.mean(rank<=3)))
        out.append(row)
pairs=read('spatial/core_pairs.json')
obs=read('results/spatial/core_scores.json')
assert len(pairs)==len(obs)==577
for r,v in zip(pairs,obs):
    a=np.array(v['native'])
    out.append(stat('MSDS-proxy',len(r['targets']),len(a),a,r['stop']-r['start'],r['ranks']['native']))
assert sum(e.get('windows',0) for e in out)==420
groups=[]
for name in ['MSDS-direct','SWaT','WADI.A2','MSDS-proxy']:
    for cat in ['all','1','>1']:
        g=[r for r in out if r['panel']==name and (cat=='all' or bool(r['one_patch'])==(cat=='1'))]
        if not g: continue
        line=dict(panel=name,patch=cat,n=len(g),median=float(np.median([r['input_length'] for r in g])),N=g[0]['channels'])
        for k in ['reciprocal','top1','recall']:
            if k in g[0]:line[k]=float(np.mean([e[k] for e in g]))
        for k in ['equal_n','one_ev','some_tie','top_tie']:
            if k in g[0]:line[k]=sum(e[k] for e in g)
        if 'peak_rank' in g[0]:
            line['peak_improve']=sum(int(e['peak_rank']<e['first_rank']) for e in g)
            line['peak_hurt']=sum(int(e['peak_rank']>e['first_rank']) for e in g)
        groups.append(line)
        print(line)
(O/'case_stats.json').write_text(json.dumps({'archive_training_sha256':report['sha'],'panels':groups},indent=2)+'\n')
