"""Score on the same periods as 19k publication. No event annotations in paired.py inference."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import json, numpy as np,pandas as pd
from scipy.stats import spearmanr
from census import ROOT,read
from TSB_AD.evaluation.basic_metrics import basic_metricor
period=pd.read_csv(ROOT/'expected.csv').set_index('file').period
reference=pd.read_csv(ROOT/'Multi_MR-TRACE(ZS).csv').set_index('file')['VUS-PR']
def score(path):
    with np.load(path,allow_pickle=False) as a:
        name=str(a['fname'])
        x,y=read(next(r for r in json.loads((ROOT/'eva.json').read_text()) if r['file']==name))
        z=a['base'];rows=[]
        assert y.shape==z.shape
        for k in a.files:
            if k=='fname':continue
            v=a[k]
            pr=basic_metricor().RangeAUC_volume_opt(labels_original=y,score=v,windowSize=int(period[name]),thre=250)[-1]
            rows.append(dict(file=name,source=name.split('_')[1],method=k,n=len(z),pr=float(pr),h100_pr=reference[name],
                rho=float(spearmanr(v,z).statistic),mae=float(abs(v-z).mean()),maxdiff=float(abs(v-z).max())))
    return rows
if __name__=='__main__':
    import time
    with ProcessPoolExecutor(max_workers=8) as pool:
        remaining={}
        for i in range(400):
            for p in sorted(Path('cases').glob('*.csv')):
                if p.stem not in remaining:
                    remaining[p.stem]=pool.submit(score,p.with_suffix('.npz'))
            rows=[]
            for k,job in remaining.items():
                if job.done(): rows.extend(job.result())
            if rows:
                pd.DataFrame(rows).to_csv('paired_results.csv',index=False)
                print(len(rows)//6,'complete of',len(remaining))
            if len(rows)//6>=16 or Path("stopgrade").exists():break
            time.sleep(4)
    print('DONE')
