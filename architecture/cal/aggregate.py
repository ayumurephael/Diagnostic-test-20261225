from pathlib import Path
import pandas as pd, numpy as np, json,sys,os
os.chdir(Path(__file__).resolve().parent)
a=pd.read_csv('per_file.csv')
d=pd.read_csv('streams.csv')
f=pd.read_csv('tail.csv')
sources=sorted(a.source.unique());assert len(sources)==17
names=list(a.columns[7:])
rng=np.random.default_rng(271828)
sample=rng.integers(0,len(sources),(20000,len(sources)))
c=a.groupby('source').size().values
size=c[sample].sum(1)
S=2*((np.arange(2**17,dtype=np.int32)[:,None] >> np.arange(17))&1)-1
uniq=~a.sha.duplicated()
nog=a.source!='GHL'
ng=~a.source.isin(['GHL','Exathlon'])
rows=[]
m=a[names]*100
dlt=m.sub(m['self'],axis=0)
mb=m.groupby(a.source).mean()
sums=dlt.groupby(a.source).sum()
for k in names:
    v=m[k];u=dlt[k];dg=sums[k].values
    bs=dg[sample].sum(1)/size
    lower,upper=np.quantile(bs,[.025,.975])
    loo=(dg.sum()-dg)/(len(a)-c)
    p=np.mean(np.abs(S @ dg)>=abs(dg.sum())-1.e-10)
    rows.append(dict(method=k,mean=v.mean(),delta=u.mean(),dedup=v[uniq].mean(),macro=mb[k].mean(),no_GHL=v[nog].mean(),no_GHL_EX=v[ng].mean(),
        wins=(u>1.e-8).sum(),ties=(np.abs(u)<=1.e-8).sum(),losses=(u< -1.e-8).sum(),source_wins=(dg>1.e-8).sum(),source_losses=(dg< -1.e-8).sum(),
        ci_lo=lower,ci_hi=upper,p=p,loo_lo=loo.min(),loo_hi=loo.max(),active_mean=v[a.active.eq(1)].mean(),weak_mean=v[a.active.eq(0)].mean()))
r=pd.DataFrame(rows).set_index('method')
r['holm']=1.
i=r.drop(index='self').sort_values('p')
r.loc[i.index,'holm']=np.minimum(1.,np.maximum.accumulate(i.p.values*np.arange(len(i),0,-1)))
r.to_csv('methods.csv')
mb.to_csv('by_source.csv')
a.index=a.file
a[['source','self','base','active','raw_active']].assign(gain=(a.self-a.base)*100).sort_values('gain').to_csv('file_gain.csv')
unit=d.drop_duplicates('file',keep='first')
lb=a.active.eq(1)
sstats=a.assign(gain=(a.self-a.base)*100).groupby('source').agg(files=('sha','count'),unique=('sha','nunique'),activated=('active','sum'),new=('self','mean'),old=('base','mean'),avg_pp=('gain','mean'),total_pp=('gain','sum'))
sstats.total_pp/=len(a)
sstats.to_csv('source_contribution.csv')
ff=f.groupby(['method','d'])[['fpr1','fpr5','tpr1','tpr5']].mean().mul(100)
ff.to_csv('tail_rates.csv')
v=d[d.active==1].copy();v['group']=np.where(v.source=='GHL','GHL','Other')
mass=v.groupby(['group','d'])[['normal_pre_share','normal_post_share','event_pre_share','event_post_share']].mean()*100
mass.to_csv('mass.csv')
aux=dict(files=len(a),unique=a.sha.nunique(),sources=len(sources),points=int(a.n.sum()),trigger=int(lb.sum()),raw_trigger=int(a.raw_active.sum()),trigger_flip=int((a.active!=a.raw_active).sum()),
    no_support=int((unit.gate==0).sum()),GHL=float(sstats.loc['GHL','total_pp']),EX=float(sstats.loc['Exathlon','total_pp']),baseline_delta=float(r.loc['self','mean']-r.loc['base','mean']))
data=dict(meta=aux,methods=r.to_dict('index'),sources=sstats.to_dict('index'),tail=ff.reset_index().to_dict('records'),mass=mass.reset_index().to_dict('records'))
Path('summary.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
print(aux)
print(r[['mean','delta','dedup','macro','no_GHL','ci_lo','ci_hi','p','holm']].round(4))
print(sstats.round(4))
print(ff.round(2))
print(mass.round(2))