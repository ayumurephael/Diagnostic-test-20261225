"""Post-hoc diagnostics prompted by the first fixed run. No model selection."""
from run import *
def intervene(z):
    on,ok,H,U,V,E,rel,pen=penalties(z)
    low=c._mild(z)
    n=z.shape[1]; ngrid=(n+D-1)//D
    w=np.array([np.median([c._stats(v) for v in np.array_split(row,8)],axis=0) for row in z])
    control=SP(z).mean(0)
    vals={}
    def adjusted(valid):
        return c._adjust(z,w[:,0]*valid,SP(w[:,2])*valid)
    for k,subset in [('all',np.ones(6,dtype=bool)),('double',ngrid>=32768),('half',ngrid>=8192)]:
        vals[k]=adjusted(subset) if on else low
    vals['unsupported']=SP(z[~ok]).mean(0) if on and (~ok).any() else (control if on else low)
    vals['supported']=SP(z[ok]).mean(0) if on else low
    vals['coarse']=SP(z[-2:]).mean(0) if on else low
    vals['cal_supported']=SP(z[ok]-pen[ok]).mean(0) if on else low
    vals['smooth']=c._adjust(z,np.minimum(ngrid/16384,1)*w[:,0],SP(w[:,2])*np.minimum(ngrid/16384,1)) if on else low
    route={}
    for k,delta in [('up',1.),('down',-1.)]:
        vals[k]=c.predict(z+delta)
        route[k+'_flip']=int(c._active(c._references(z+delta)[2],ok)!=on)
        vals[k+'_fixed']=c._adjust(z+delta,(w[:,0]+delta)*ok,SP(w[:,2]+2*delta)*ok) if on else c._mild(z+delta)
    vals['unifraw']=control
    vals['self']=c.predict(z)
    return vals,route
def compute(arg):
    k,task=arg
    n,period,events,root=task
    raw=level(root/(k+'.xz'),index[k])
    z=restored(raw,n)
    out,route=intervene(z)
    y=np.zeros(n,dtype=int)
    for i,j in events:y[i:j]=1
    values=grade_many(y,{k:MinMaxScaler().fit_transform(v[:,None]).ravel() for k,v in out.items()},period)
    return k,dict(**values,**route)
if __name__=='__main__':
    a=pd.read_csv('per_file.csv')
    q={}
    events=ranges(load('events.csv'),'stop')
    for r in a.itertuples():
        q[r.sha]=(r.n,r.period,events[r.file],cache)
    with ProcessPoolExecutor(max_workers=4) as e:
        parsed=dict(e.map(compute,sorted(q.items(),key=lambda kv:-kv[1][0])))
    v=pd.DataFrame([dict(file=r.file,sha=r.sha,source=r.source,active=r.active,**parsed[r.sha]) for r in a.itertuples()])
    np.testing.assert_allclose(a.self,v.self,rtol=0,atol=1e-10)
    np.testing.assert_allclose(a.base,v.unifraw,rtol=0,atol=1e-10)
    v.to_csv('intervention_files.csv',index=False)
    target=v.columns[4:-2]
    x=v[target]*100
    out=pd.DataFrame(dict(overall=x.mean(),GHL=x[v.source=='GHL'].mean(),without_GHL=x[v.source!='GHL'].mean(),Exathlon=x[v.source=='Exathlon'].mean(),rest=x[~v.source.isin(['GHL','Exathlon'])].mean(),
        active_nonG=x[(v.source!='GHL')&v.active.eq(1)].mean(),dedup=x[~v.sha.duplicated()].mean()))
    print(out.round(3).to_string())
    print(v[['up_flip','down_flip']].sum())
    out.to_csv('interventions.csv')