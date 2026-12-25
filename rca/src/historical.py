"""Extract the local project comparison, not an external leaderboard or an additional re-run."""
from pathlib import Path
from bs4 import BeautifulSoup
import numpy as np,json,csv
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("previous_report", type=Path, help="Earlier HTML report containing the original external benchmarks")
parser.add_argument("--output", type=Path, default=Path('historical.csv'))
args = parser.parse_args()
p = args.previous_report
h=BeautifulSoup(p.read_text(encoding='utf-8'),'html.parser')
table=next(t for t in h.select('table') if 'KernelSHAP' in t.get_text() and 'Hit@1' in t.get_text())
rows=[]
for tr in table.select('tbody tr'):
    name=' '.join(tr.th.stripped_strings)
    if 'SRSA-256' in name:continue
    x=[float(v.get_text(strip=True)) if v.get_text(strip=True)!='—' else np.nan for v in tr.select('td')]
    if len(x)!=12:continue
    for ds,vals in zip(['MSDS 服务','MSDS 代理','SWaT','WADI.A2'],np.array(x).reshape(4,3)):
        rows.append([ds,name,vals[1],vals[0],vals[2]])
assert len(rows)==64
with open(args.output,'w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['panel','method','MRR_pct','Hit@1_pct','Recall@3_pct']);w.writerows(rows)
