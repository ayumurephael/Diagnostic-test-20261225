from run import *
import importlib.util
path=runs/'2026-12-21-mr-trace-zs/official/TSB_AD/evaluation/basic_metrics.py'
spec=importlib.util.spec_from_file_location('bm',path);bm=importlib.util.module_from_spec(spec);spec.loader.exec_module(bm)
events=ranges(load('events.csv'),'stop')
out=[]
for row in json.loads(load('baseline.json'))['series']:
    nm=row['file']
    if nm[:3] not in ('133','134','197','078'):continue
    n=row['n'];k=row['source_sha']
    raw=level(cache/(k+'.xz'),index[k]);z=restored(raw,n)
    y=np.zeros(n,dtype=int)
    for a,b in events[nm]:y[a:b]=1
    v=dict(counter(raw,z));v.update({m:x for m,x,_ in alternative(z)})
    for m in ('self','rms','rank','purge','gumbel','evalue'):
        s=MinMaxScaler().fit_transform(v[m][:,None]).ravel()
        fast=grade_many(y,{m:s},row['period'])[m]
        official=bm.basic_metricor().RangeAUC_volume_opt(y,s,row['period'],250)[-1]
        out.append(dict(file=nm,method=m,fast=fast,official=official,abs_error=abs(fast-official)))
        assert abs(fast-official)<1.e-10
a=pd.DataFrame(out)
a.to_csv('spot.csv',index=False)
print(a.abs_error.max(),len(a))