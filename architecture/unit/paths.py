"""Raw/statistics factorial intervention and independent T/C clamping at ATF, all in FP32."""
from paired import *
def mae(v):return float(v.abs().mean())
def rms(v):return float(v.square().mean().sqrt())
@torch.inference_mode()
def probe(m,x,j,name,number,c,k=0):
    # One channel only, exactly representable positive multiplier. No labels consulted.
    v=x.copy();v[:,j]=x[:,j]*c+k
    X=np.stack((x,v))
    z=normalize(X,'published');eq=normalize(X,'eq');nz=normalize(X,'nz')
    lo,med,hi=np.quantile(x[:,j],[.25,.5,.75]);iqr=hi-lo
    record=dict(group=name,file=number,j=int(j),factor=c,shift=k,iqr=float(iqr),extent=float(np.abs(x[:,j]-med).max()),
        pub_max=float(abs(z[0]-z[1]).max()),eq_max=float(abs(eq[0]-eq[1]).max()),nz_max=float(abs(nz[0]-nz[1]).max()),
        clipped0=int((abs(z[0,:,j])==30).sum()),clipped1=int((abs(z[1,:,j])==30).sum()))
    scale_iter=iter((1,8,32))
    cache={}
    def intervene(mod,args):
        d=next(scale_iter)
        u=args[0].clone()
        # 0 = unmodified, 1 = transformed, 2 = values only, 3 = statistics only.
        assert u.shape[0]==4
        u[2,...,24:]=u[0,...,24:]
        u[3,...,:8]=u[0,...,:8]
        record['value'+str(d)]=rms(u[1,...,:8]-u[0,...,:8])
        record['stat'+str(d)]=rms(u[1,...,24:]-u[0,...,24:])
        return (u,)
    def tok(mod,args,y):
        d=(1,8,32)[cache.get('count',0)];cache['count']=cache.get('count',0)+1
        record['token'+str(d)]=rms(y[1]-y[0])
    def pre(mod,args):
        cache['args']=({d:z.clone() for d,z in args[0].items()},*args[1:])
    hooks=[m.tokenizer.register_forward_pre_hook(intervene),m.tokenizer.register_forward_hook(tok),m.atf.register_forward_pre_hook(pre)]
    try: result=m(torch.tensor(z[[0,1,1,1]],device='cuda'))
    finally:
        for handle in hooks:handle.remove()
    i=result[1]-result[0]
    record.update(total=mae(i),delta_max=float(i.abs().max()),values_only=mae(result[2]-result[0]),
        stats_only=mae(result[3]-result[0]),input_interaction=mae(result[1]-result[2]-result[3]+result[0]))
    h,masks,clocks,valid=cache['args']
    def decode(features):
        w=m.atf(features,masks,clocks,valid)
        observed=torch.ones(4,x.shape[1],w.shape[2]*8,dtype=torch.bool,device=w.device)
        # Preserve exact decoder partition and call path.
        step=min(net.PATCH_TILE,max(1,8192//(4*x.shape[1]*8)))
        return torch.cat([m._decode(w[:,:,s:s+step],observed[:,:,s*8:(s+step)*8]) for s in range(0,w.size(2),step)],1)[:,:len(x)]
    pair={}; scales={}; neutral={}
    for d,v in h.items():
        tm,cm=v.chunk(2,dim=-1)
        record['temporal'+str(d)]=rms(tm[1]-tm[0])
        record['relational'+str(d)]=rms(cm[1]-cm[0])
        pair[d]=torch.cat((tm[[0,1,1,0]],cm[[0,1,0,1]]),-1)
        neutral[d]=torch.cat((tm[[0,1,0,1]],torch.zeros_like(cm)),-1)
        scales[d]=v[[0,int(d==1),int(d==8),int(d==32)]]
    streams=decode(pair)
    byscale=decode(scales)
    noc=decode(neutral)
    torch.testing.assert_close(streams[:2],result[:2],atol=1.e-6,rtol=1.e-5)
    record.update(t_only=mae(streams[2]-streams[0]),c_only=mae(streams[3]-streams[0]),
      branch_interaction=mae(streams[1]-streams[2]-streams[3]+streams[0]),
      no_rel=mae(noc[1]-noc[0]),only1=mae(byscale[1]-byscale[0]),only8=mae(byscale[2]-byscale[0]),only32=mae(byscale[3]-byscale[0]))
    # Unit equivariant normalization control, same channel & paired inputs.
    norm_pred=m(torch.tensor(np.concatenate((eq,nz)),device='cuda'))
    record.update(eq_mae=mae(norm_pred[1]-norm_pred[0]),nz_mae=mae(norm_pred[3]-norm_pred[2]))
    return record
def synthetic(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(512,8)).astype('float32')
    # Binary-quantized values allow exact affine offsets and gains.
    x=np.rint(x*128)/128
    x[:,0]=0.
    for t in (7,95,190,295,405,466):x[t:t+8,0]=1.
    return x
if __name__=='__main__':
    m=setup();reports=[]
    def add(*args):
        row=probe(m,*args);reports.append(row)
        print(row['group'],row['file'],round(row['total'],5),row['eq_mae'])
        pd.DataFrame(reports).to_csv('paths.csv',index=False)
    for seed in range(4):
        x=synthetic(seed)
        for group,j,c,b in [('sparse',0,16.,0),('offset',0,1.,32.),('regular',1,16.,32.),('floor',1,1/1024.,0),('small',1,1/2048.,0),('constant',2,16.,32.)]:
            if group=='constant': x[:,2]=1.
            add(x,j,group,seed,c,b)
    rows=json.loads((ROOT/'eva.json').read_text())
    cases=[1,2,3,10,16,18,32,41,57,58,70,116,138,144,156,166,171,174,175,177,188,193]
    for num in cases:
        r=next((v for v in rows if int(v['file'][:3])==num),None)
        if not r:continue
        data,_=read(r)
        for start in range(0,len(data)-511,512):
            x=data[start:start+512]
            lo,med,hi=np.quantile(x,[.25,.5,.75],axis=0);radius=abs(x-med).max(0)
            choices=np.flatnonzero((lo==hi)&(radius>0))
            if not len(choices):continue
            # First eligible window, then prefer a channel close to unit amplitude for legibility.
            j=choices[np.argmin(abs(np.log2(radius[choices])))]
            add(x,j,'real',r['file']+'@'+str(start),16.)
            break
    print('DONE',torch.cuda.max_memory_reserved()/2**30)
