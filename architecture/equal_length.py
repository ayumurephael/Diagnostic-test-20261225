"""Match detector length at 2048; change physical support. Replace statistic slots only.
Complement to equal-physical-support experiments in intervene.py. No scoring by labels.
"""
from intervene import model,mr,np,pd,Path,torch,data,hashlib
import json
from scipy.signal import lfilter
@torch.inference_mode()
def audit(pairs):
    feat=[]; pool=('amplitude','change','extrema','level','all','native','coarse','middle')
    def change(module,ins):
        x=ins[0].clone()
        k=len(feat)
        h=x.reshape(len(pool)+1,2,*x.shape[1:])
        st=h[0,...,-8:].clone()
        feat.append(st.double().mean((1,2)).cpu().numpy())
        for i,ids in enumerate(((1,7),(4,5),(2,3),(0,6),range(8),range(8),range(8),range(8))):
            if i>=5 and k!=[0,2,1][i-5]:continue
            for j in ids:h[1+i,...,-8+j]=0
        return (x,)
    hook=model.tokenizer.register_forward_pre_hook(change)
    try:
        inp=np.tile(pairs,(1+len(pool),1,1))
        z=model(torch.as_tensor(inp,device='cuda')).cpu().numpy().reshape(len(pool)+1,2,-1)
    finally:hook.remove()
    assert len(feat)==3
    out={}
    for name,v in zip(('base',)+pool,z):
        out[name+'_gap']=float(abs(v[0].mean()-v[1].mean()))
        out[name+'_sd']=float(v.std(1).mean())
        out[name+'_drift']=float(np.abs(v-z[0]).mean())
        out[name+'_bias']=float(v[1].mean()-v[0].mean())
    for d,mat in zip((1,8,32),feat):
        for h,k in enumerate(('mean','sd','min','max','d1','d2','med','iqr')):
            for i in (0,1):out[f'int{d}_{k}_{i}']=float(mat[i,h])
    return out
def make(v):
    start=32*((len(v)-65536)//64)
    a=v[start:start+65536]
    return mr.normalize_windows(np.stack((a[31744:33792],a.reshape(2048,32,-1).mean(1,dtype='d').astype('f'))))
def data_iter():
    rng=np.random.default_rng(17)
    for i in range(16):
        x=rng.standard_normal((65536,8))
        for k,y in [('white',x),('smooth',lfilter([np.sqrt(1-.99**2)],[1,-.99],x,axis=0))]:
            yield k,k+str(i),y.astype('f'),-1
    for r in pd.read_csv('pairs.csv').query('d==32 and n>=65536').itertuples():
        assert hashlib.sha256((data/r.file).read_bytes()).hexdigest()==r.uniq
        a=pd.read_csv(data/r.file).dropna()
        start=32*((len(a)-65536)//64)
        yield r.source,r.file,a.iloc[:,:-1].values.astype('f'),float(a.Label.iloc[start:start+65536].mean())
if __name__=='__main__':
    out=[]
    for k,f,v,rate in data_iter():
        row=dict(src=k,file=f,rate=rate,**audit(make(v)));out.append(row)
        print(len(out),f[:14],round(row['base_gap'],3),round(row['change_gap'],3))
        pd.DataFrame(out).to_csv('fixed.csv',index=False)
    a=pd.DataFrame(out)
    print(a.filter(regex='_gap$').groupby(a.src.where(a.rate<0,'real')).mean().T)
