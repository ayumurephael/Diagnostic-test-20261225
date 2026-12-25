"""External evaluation only. No fit to TSB, same scale-affine map over all files."""
from population import *
ab=json.loads((ROOT/'affine.json').read_text())
def evaluate(f):
    y,z=get(f)
    n=len(y)
    L=np.stack([np.repeat(x,d)[:n] for x,d in zip(z,D)])
    H=np.stack([grid._restore(x,n,d) for d,x in zip(D,z)])
    A,B=np.asarray([ab['full'+str(d)] for d in D]).T
    assert (A>0).all()
    def maps(x):return A[:,None]*x+B[:,None]
    def fuse(x):return np.logaddexp(0,x).mean(0)
    variants={'nativeAvg':fuse(L),'affineBefore':fuse(maps(L)),'afterMax':fuse(H),'affineMax':fuse(maps(H)),'current':calibrate.predict(H),'affineSelf':calibrate.predict(maps(H))}
    for name,x,r in zip(('joint','jointMax'),(L,H),json.loads((ROOT/'joint.json').read_text())):
        variants[name]=np.einsum('ij,i->j',x,np.array(r['coef']))+r['bias']
    out=grade_many(y,variants,int(f['period']))
    assert abs(float(f['self'])-out['current'])<1e-10
    for label,h in [('native',L),('fit',maps(L)),('max',H),('maxFit',maps(H))]:
        out[label+'_nll']=float(np.mean(np.logaddexp(0,h)-h*y))
        out[label+'_brier']=float(np.mean((1/(1+np.exp(-h))-y)**2))
    return f['sha'],out
if __name__=='__main__':
    unique={r['sha']:r for r in rows}
    with ProcessPoolExecutor(4) as ex:
        scored=dict(ex.map(evaluate,unique.values()))
    a=pd.DataFrame([dict(file=r['file'],source=r['file'].split('_')[1],sha=r['sha'],**scored[r['sha']]) for r in rows])
    a.to_csv(ROOT/'affine_transfer.csv',index=False)
    print(a.mean(numeric_only=True))
