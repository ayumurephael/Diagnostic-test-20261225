"""Check exported event-level reads against the independent P0 pilot NPZ files."""
from pathlib import Path
import csv, json, sys, re, hashlib, os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
here=Path(__file__).resolve().parent
out=here/'p0'
pkg=here.parent/'MRTRACE_RCA'
LOCAL=Path(os.environ.get('RCA_LOCAL_ROOT',pkg/'local')).resolve()
sys.path.insert(0,str(pkg))
sys.dont_write_bytecode=True
from app import experiment as ref
roster={ref.uid(e):e for e in ref.roster()}
with (out/'event_metrics.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
v=json.loads((out/'verification.json').read_bytes())
assert v['script_sha256']==ref.sha(here/'analyze.py')
assert v['cache_runtime_sha256']==ref.sha(LOCAL/'cache/runtime.json')
assert len(rows)==2400
links=re.findall(r'\]\(([^)]+)\)',(out/'README.md').read_text(encoding='utf-8'))
assert len(links)>=10 and all((out/link).is_file() for link in links)
result={'archive_drift_sentinel':'-1 means no matching upstream arm for polarity_noATF','links_checked':len(links),
        'scope':'4x8 raw, lse4, second × avg, ema60. Max subtraction absent in pilot. Checked separately in analyze.py',
        'event_csv_sha256':ref.sha(out/'event_metrics.csv'),'arms':{}}
for arm in ('pair','polarity','pair_noATF','polarity_noATF'):
    fn=LOCAL/'scores/pilot'/arm/'events.npz'
    with np.load(fn,allow_pickle=False) as f: d=dict(f)
    ids={u:i for i,u in enumerate(d['events'].tolist())}
    methods={u:i for i,u in enumerate(d['keys'].tolist())}
    seen=set()
    maxdiff=0
    for r in rows:
        m,w=r['rule'].split('/')
        if r['arm']!=arm or m=='max':continue
        i=ids[r['uid']];j=methods[f'{arm}/4x8/{m}/max/{w}']
        assert (i,j) not in seen
        seen.add((i,j))
        e=roster[r['uid']]
        assert r['event']==e['event']
        assert r['top3'].split('|')==[e['candidates'][idx] for idx in d['top'][i,j]]
        assert int(r['first_target_rank'])==d['rank'][i,j]
        assert int(r['first_tie'])==int(d['ties'][i,j]>1)
        maxdiff=max(maxdiff,abs(float(r['uniform_Hit1'])-d['expected_hit_random_tie'][i,j]),
                    *abs(np.array([float(r[k]) for k in ('MRR','Hit1','Recall3')])-d['scores'][i,j]))
    assert len(seen)==450 and maxdiff<=1e-12, (arm,len(seen),maxdiff)
    result['arms'][arm]=dict(sha256=ref.sha(fn),event_methods=len(seen),maximum_absolute_error=float(maxdiff))
(out/'pilot_comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('PASS',json.dumps(result,ensure_ascii=False))
