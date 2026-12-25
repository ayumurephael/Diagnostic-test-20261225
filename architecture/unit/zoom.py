"""Post hoc diagnosis of 166. Pre-existing protocol, no optimization by file."""
from paired import *
import os; sys.path.append(os.path.expanduser('~/.cache/mr-trace-zs-cpu-20261221'))
from TSB_AD.evaluation.basic_metrics import basic_metricor
@torch.inference_mode()
def main():
    m=setup()
    r=next(v for v in json.loads((ROOT/'eva.json').read_text()) if v['file'].startswith('166_'))
    x,y=read(r);n=len(y)
    configs={'base':('published',1.),'all':('published',1./1024.),'c0':('published',1./1024.),'others':('published',1./1024.),'milli':('published',.001),'kilo':('published',1000.),'eq':('eq',1.),'eq_milli':('eq',.001),'eq_kilo':('eq',1000.)}
    z={k:np.empty((6,n)) for k in configs}
    effects=[]
    for i,d in enumerate(D):
        native=view(x,d);starts=inds(len(native));length=min(2048,len(native))
        anchors=np.arange(0,n,d);centers=(anchors+np.minimum(anchors+d,n)-1)*.5
        arrays={}
        for k,(method,c) in configs.items():
            v=view(x*c,d)
            if k=='c0':v[:,1:]=native[:,1:]
            if k=='others':v[:,0]=native[:,0]
            w=np.stack([v[s:s+length] for s in starts]);u=normalize(w,method)
            arrays[k]=u
            span=np.diff(np.quantile(w[:,:,:1],[.25,.75],axis=1),axis=0).ravel()
            effects.append(dict(d=d,k=k,iqr_min=float(span.min()),iqr_max=float(span.max()),n_sub=int((span<.001).sum()),N=len(span),input_rms=float(np.sqrt((u[:,:,0]**2).mean())),max_abs=float(abs(u-arrays['eq' if k.startswith('eq') else 'base']).max())))
        stuff=np.concatenate(list(arrays.values()))
        response=np.concatenate([batch(m,stuff[j:j+3]) for j in range(0,len(stuff),3)])
        for k,ans in zip(arrays,np.split(response,len(arrays))):
            raw=np.zeros(len(native));ct=np.zeros(len(native))
            for j,s in enumerate(starts):
                raw[s:s+length]+=ans[j];ct[s:s+length]+=1
            z[k][i]=scoremod._restore(raw/ct,centers,n,d)
    period=int(pd.read_csv(ROOT/'expected.csv').set_index('file').loc[r['file'],'period'])
    pred={k:scoremod._fuse(a) for k,a in z.items()}
    np.savez_compressed('zoom.npz',y=y,**pred)
    pd.DataFrame(effects).to_csv('zoom_d.csv',index=False)
    out=[]
    for k,v in pred.items():
        pr=basic_metricor().RangeAUC_volume_opt(labels_original=y,score=v,windowSize=period,thre=250)[-1]
        out.append(dict(method=k,pr=pr,rho=spearmanr(v,pred['base']).statistic))
    print(out);pd.DataFrame(out).to_csv('zoom.csv',index=False)
if __name__=='__main__':main()
