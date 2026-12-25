from pathlib import Path
import hashlib,json,zipfile,numpy as np
from bs4 import BeautifulSoup
from urllib.parse import unquote
from layout import ROOT, INPUT, RESULTS as R, REPORT
for k,sha in [('records.zip','0a8c640f08fca9cb56df2ef5cdd57a02082c8dfb6c22d3e8bffd6bdf6caa32fc'),('stress.zip','948b0ac42f5dfd9e1787d044dae882eef592900c536a62742689cd46e05333f5'),('history.json','0c6c45281b35f80b5afbb11d6a87e15e0e0e2613f2bc7f3cc1d11095e28f27d0')]:
    assert hashlib.sha256((INPUT/k).read_bytes()).hexdigest()==sha
def load(k):return json.loads((R/(k+'.json')).read_bytes())
rows=load('full_events');S=load('summary')
assert len(rows)==652
assert sum(e['patches']==1 for e in rows)==508
assert np.max(np.array(load('unit-support'))[:,1:])==0
T=json.loads((INPUT/'depth_check.json').read_bytes());assert len(T)==24 and np.max(np.array(T)[:,3:])==0
assert max(e['drift'] for e in rows)<1e-6
for task,inds in [('core',[0,1,2]),('proxy',[3])]:
    for src in [S,load('stress')]:
        for k,result in src[task].items():
            recomputed=np.array([np.mean([e['scores'][k] for e in rows if e['i']==i],0) for i in inds])
            np.testing.assert_allclose(recomputed,result['group'])
            np.testing.assert_allclose(recomputed.mean(0),result['macro'])
assert all(np.allclose(e['scores']['combined_step'],e['scores']['four_native']) for e in rows)
for p in [REPORT]:
    html=p.read_text(encoding='utf8')
    assert '__DATA__' not in html and '__STRESS__' not in html
    soup=BeautifulSoup(html,'html.parser')
    for a in soup.select('a[href]'):
        u=unquote(a['href'])
        if u.startswith('#'):assert soup.find(id=u[1:]),u
        elif '://' not in u:assert (ROOT/u.split('#')[0]).is_file(),u
    if p == REPORT:
        data=json.loads(soup.select_one('#matrixData').string)
        assert len(data)==75 and all(len(a['data'])==4 and len(a['data'][0])==len(a['ids']) for a in data)
        for d in data:
            assert all(k in d['fused'] for k in ('r0','r1','r2','native','scan1','pair','paired','four_native'))
    print(p.name,len(soup.select('table')),'tables',len(soup.select('a[href]')),'links')
print('Numerical summaries, identities, local links and 75 interactive events passed.')
