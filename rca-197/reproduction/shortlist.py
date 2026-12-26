"""Secondary evidence ablation on a shared, frozen single-route tensor.

Define shortlist from A only. Preserve a prefix, rescore the remainder within
the shortlist by one of several deterministic rules, then retain A's tail.
Neither truth nor source is available to the score function.
"""
from pathlib import Path
import sys, hashlib, json
import numpy as np
from scipy.stats import rankdata
from analyze import E,G,O,src,LOCAL,MAIN,table,write,avg,paired,MET,SOURCES,uid,fmt,folds
from app.experiment import vectors,evaluate,getz,aggregate
from app.plan import JOBS
from app.collect import packs
out=O/'shortlist';out.mkdir(exist_ok=True)
spec=[('4x8',*v) for v in [('lse4','max','ema60'),('second','max','avg'),('raw','max','r1')]]
def decide(z,h,tie):
    A,B,C=vectors(z,h,spec)
    a=tie[np.argsort(-A[tie],kind='stable')]
    rankings=rankdata(-np.stack([A,B,C]),axis=1,method='average')
    schemes={'B':B,'C':C,'AB':-(rankings[0]*rankings[1]),'AC':-(rankings[0]*rankings[2]),
             'BC':-(rankings[1]*rankings[2]),'ABC':-rankings.prod(0)}
    methods=['A'];vectors_out=[A]
    for prefix in [1,2]:
        for n in [4,6,len(A)]:
            rest=a[prefix:n]
            for key,s in schemes.items():
                # Tied scores in the second list are resolved by the same fixed SHA priority.
                available=tie[np.isin(tie,rest)]
                ordered=available[np.argsort(-s[available],kind='stable')]
                order=np.r_[a[:prefix],ordered,a[n:]]
                assert len(np.unique(order))==len(A)
                v=np.empty(len(A),float);v[order]=-np.arange(len(A))
                methods.append(f'keep{prefix}-to'+(str(n) if n!=len(A) else 'all')+'-'+key)
                vectors_out.append(v)
    return methods,np.stack(vectors_out)
def run(arm):
    records=[]
    for e,d,z in packs(LOCAL/'cache',JOBS[arm],E):
        tie=np.argsort([hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in e['candidates']])
        names,scores=decide(z,int(d['anchor']-d['bounds'][0,0]),tie)
        records.append(evaluate(scores,e))
    m,top,r,ties,eh=[np.stack(z) for z in zip(*records)]
    assert np.array_equal(top[:,:,0],np.broadcast_to(top[:,0:1,0],top[:,:,0].shape))
    # Prefix-locked scores are already ranked, so report the original winner's tie multiplicity.
    np.savez_compressed(out/(arm+'.npz'),keys=names,events=[uid(e) for e in E],scores=m,top=top,rank=r,leader_ties=ties[:,0],leader_expected_hit=eh[:,0])
    return names,m
if __name__=='__main__':
    arms=MAIN.copy()
    if 'stability' in sys.argv:
        arms+=['polarity_'+e for e in ['shift'+str(v) for v in (-16,-8,-4,4,8,16)]+['phase'+str(v) for v in range(1,8)]]
    rows=[];sets={}
    for arm in arms:
        names,m=run(arm)
        sets[arm]=m
        s,tot=aggregate(m)
        for j,k in enumerate(names):
            g=s[j]-s[0]
            rows.append(dict(arm=arm,rule=k,**dict(zip(MET,tot[j])),**{'d_'+x:v for x,v in zip(MET,tot[j]-tot[0])},min9=g.min(),wins=int((g>1e-8).sum()),losses=int((g< -1e-8).sum()),**{a+'_'+b:v for a,q in zip(SOURCES,s[j]) for b,v in zip(MET,q)}))
    table('shortlist/summary',rows)
    picks=[];report={}
    m=sets['polarity'];s,macro=aggregate(m)
    for mode,parts in [('domain',[np.where(G==i)[0] for i in range(3)]),('family',folds())]:
        pred=np.zeros((75,3))
        for ix,group in enumerate(parts):
            active=~np.isin(np.arange(75),group)
            means=np.array([m[(G==i)&active].mean(0) for i in range(3) if ((G==i)&active).any()])
            j=int(means.mean((0,2)).argmax());pred[group]=m[group,j]
            picks.append(dict(mode=mode,fold=ix,held='|'.join(uid(E[x]) for x in group),choice=names[j],**dict(zip(MET,pred[group].mean(0)))))
        report[mode]=dict(m=fmt(avg(pred).mean(0)),s=fmt(avg(pred)))
    table('shortlist/holdout',picks)
    for j in range(len(names)):
        d=s[j]-s[0]
        if d.min()>=-1e-8 and d.max()>1e-8:
            report[names[j]]=dict(m=fmt(macro[j]),d=fmt(d),ci=fmt(paired(m[:,j]-m[:,0])))
    write('shortlist/results',report)
    print(report)
    if 'stability' in sys.argv:
        vals=[]
        for ax in ['shift','phase']:
            z=np.stack([aggregate(item)[1] for a,item in sets.items() if a.startswith('polarity_'+ax)])
            for j,key in enumerate(names):
                vals.append(dict(axis=ax,key=key,**dict(zip(MET,z[:,j].mean(0))),**{'d_'+k:v for k,v in zip(MET,(z[:,j]-z[:,0]).mean(0))},**{'min_d_'+k:v for k,v in zip(MET,(z[:,j]-z[:,0]).min(0))}))
        table('shortlist/perturbations',vals)
