"""Separate immutable model outputs, event-level scoring, controls and paired uncertainty."""
from pathlib import Path
import numpy as np, hashlib,json,io,zipfile,sys,csv
from layout import ROOT, INPUT, RESULTS as R
from readout import candidates
from scipy.special import logsumexp
D=['MSDS 服务','SWaT','WADI.A2','MSDS 指标代理']
H='6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9'
KEYS=['MRR','Hit@1','Recall@3']
def dump(name,val):
    (R/name).write_text(json.dumps(val,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
def save(name,rows):
    with open(R/name,'w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def load(z,k):
    with np.load(io.BytesIO(z.read(k)),allow_pickle=False) as f:
        assert str(f['sha'])==H
        return dict(f)
def assess(v,y,ties):
    order=np.lexsort((ties,-v)); pos=np.flatnonzero(y[order])+1
    return order,int(pos[0]),[1/pos[0],int(pos[0]==1),float((pos<=3).mean())]
def metrics(rows,fields):
    return {k:np.array([r['scores'][k] for r in rows],float) for k in fields}
def summarize(rows,panels,fields):
    groups=[metrics([r for r in rows if r['i']==i],fields) for i in panels]
    rng=np.random.default_rng(17)
    ids=[rng.integers(len(g['native']),size=(10000,len(g['native']))) for g in groups]
    out={}
    for k in fields:
        m=[g[k].mean(0).tolist() for g in groups]
        delta=[(g[k]-g['native'])[:,0] for g in groups]
        d=np.concatenate(delta)
        ci=np.quantile(np.mean([v[a].mean(1) for v,a in zip(delta,ids)],axis=0),[.025,.975])
        out[k]=dict(group=m,macro=np.mean(m,axis=0).tolist(),wins=int((d>0).sum()),loss=int((d<0).sum()),ci=ci.tolist())
    return out
def main(name):
    final=name=='records'
    z=zipfile.ZipFile(INPUT/(name+'.zip'))
    cases=json.loads(z.read('meta.json'));hist=json.loads((INPUT/'history.json').read_bytes())
    locked=np.load(ROOT/'pooling/scores.npz')
    if final:
        assert [sum(e['i']==i for e in cases) for i in range(4)]==[29,35,11,577]
        assert all(len(e['views'])==(8 if e['i']<3 else 2) for e in cases)
    rows=[];long=[];pred={};mech=[];maps=[];single_drift=[]
    for e in cases:
        i,j=e['i'],e['j'];key=f'{i}_{j}';ids=e['candidates']
        y=np.isin(ids,e['targets']);assert y.any() and not y.all()
        ties=[hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in ids]
        a=e['start'];b=e['stop']
        data={k:load(z,f'{i}-{j:03d}-{k}.npz') for k in e['views']}
        base=data['base'];block=base['block'].astype('d')
        v=candidates(data,hist[key])
        np.testing.assert_allclose(e['scores'],v['native'],atol=1e-6,rtol=0)
        if i<3:
            np.testing.assert_allclose(hist[key]['center']['level'],e['rarity'],atol=1e-8,rtol=0)
            for k,h in [('scan3','event_scan'),('paired','paired'),('half','history_weighted')]:
                if k in v:np.testing.assert_allclose(v[k],locked[f'{key}_{h}'],atol=1e-8,rtol=0)
        if 'mech/'+key+'_pair.npz' in z.namelist():
            for view in ('pair','after'):
                pack=load(z,'mech/'+key+'_'+view+'.npz')
                np.testing.assert_allclose(pack['native'],data[view]['native'][0],atol=1e-6,rtol=0)
                for k in ('mass','mm1'):v[view+'_'+k]=pack[k].astype('d')
                mass=pack['broadcast']
                v[view+'_beta']=mass.mean((0,2)).astype('d')
                mech.append(dict(i=i,j=j,view=view,n=mass.shape[-1],**{k:pack[k].tolist() for k in ('change','cos','ent','lift_deviation','gate','router')}))
        vals={k:assess(u,y,ties) for k,u in v.items()}
        np.testing.assert_allclose(vals['native'][2],[e['metrics'][k] for k in KEYS],atol=1e-12)
        score={k:r[2] for k,r in vals.items()}
        rank={k:r[1] for k,r in vals.items()}
        top={k:int(r[0][0]) for k,r in vals.items()}
        for k,(order,r,met) in vals.items():
            long.append(dict(source=D[i],index=j,event=e['event'],method=k,rank=r,winner=ids[order[0]],targets='|'.join(e['targets']),**dict(zip(KEYS,met))))
            pred[f'{key}_{k}']=v[k]
        if block.shape[-1]==1:
            single_drift.append([i,*[float(abs(base[k]-base['native']).max()) for k in ('noCompetition','noLag','fixedRead','reverseKV','uniform')]])
        seq=['r0','r1','r2','native']
        norm=base['norm'].astype('d').sum(0)
        norm=(norm[:,1:]/norm[:,:1]).tolist()
        std=[float(np.std(base[k].max(0))) for k in seq]
        gap=[float(base[k][:,y].max()-base[k][:,~y].max()) for k in seq]
        patchrank=(block[:,:,~y,:]>block[:,:,y,:].max(2,keepdims=True)).sum(2)+1
        support=(patchrank<=3).mean((0,2))
        row=dict(i=i,j=j,id=e['event'],n=b-a,C=len(ids),targets=e['targets'],windows=len(block),patches=block.shape[-1],drift=float(base['drift']),
                 scores=score,ranks=rank,top=top,norm=norm,std=std,gap=gap,support=support.tolist(),best=patchrank.min((0,2)).tolist())
        if i<3:
            for k in ('event_input','pair_input'):
                desc=e[k]
                equiv=np.asarray(desc['equiv'])
                row[k]=dict(aliases=sum(int(q in equiv[~y]) for q in equiv[y]),constant=int(np.array(desc['constant'])[y].sum()),clipped=float(np.mean(np.array(desc['clip'])[y])))
            # Single representative window selected for visual inspection only. Include every candidate.
            true=vals['native'][0]; t=int(true[y[true]][0]);r=int(true[~y[true]][0])
            win=int(block[:,3,t,:].max(-1).argmax())
            maps.append(dict(i=i,j=j,id=e['event'],n=b-a,ids=ids,t=t,r=r,truth=np.flatnonzero(y).tolist(),
                top=top,ranks=rank,gap=gap,bounds=(base['bounds'][win]-a).tolist(),win=win,nwin=len(block),
                data=block[win].round(4).tolist(), fused={k:np.lexsort((ties,-v[k]))[:3].tolist() for k in ('r0','r1','r2','native','scan1','scan3','paired','half','combined','pair','four_native') if k in v}))
        rows.append(row)
    whole={};tab=[]
    for kind,panels in [('core',[0,1,2]),('proxy',[3])]:
        t=[r for r in rows if r['i'] in panels]
        if not t:continue
        fields=[k for k in t[0]['scores'] if all(k in r['scores'] for r in t)]
        whole[kind]=summarize(t,panels,fields)
        for k,p in whole[kind].items():
            for i,met in zip(panels,p['group']):tab.append(dict(source=D[i],method=k,**dict(zip(KEYS,met))))
            if kind=='core':tab.append(dict(source='三源宏平均',method=k,**dict(zip(KEYS,p['macro']))))
        print(kind,len(t),sum(r['windows'] for r in t),sum(r['patches']==1 for r in t),'drift',max(r['drift'] for r in t))
        for k,p in whole[kind].items():
            if kind=='core' or k in ('native','r1','r2','pair','scan3','paired','half','combined','rarity'):
                print(f"{k:18s}",' '.join('%5.2f'%(a*100) for a in p['macro']),'|',' '.join('%5.2f'%(g[0]*100) for g in p['group']),p['wins'],p['loss'])
    if final:
        assert len(mech)==150
        assert sum(r['windows'] for r in rows if r['i']<3)==420
        dump('events.json',rows);dump('summary.json',whole);dump('atlas.json',maps);dump('mechanisms.json',mech);dump('unit-support.json',single_drift)
        save('metrics.csv',tab);save('event_scores.csv',long)
        np.savez_compressed(R/'candidates.npz',**pred)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'records')
