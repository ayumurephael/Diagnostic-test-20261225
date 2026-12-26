"""Summary tables in percentage points, paired comparisons and source-deletion checks."""
from pathlib import Path
import csv,json,sys
import numpy as np
from replay import SOURCE,METRIC
from verify import BEST,RULES
U=RULES['ema']
SIMPLE=RULES['simple'];DY=RULES['dynamic'];N='base/lme/r3';PA='pair/max/r3'
KEEP=[N,'base/max/r3','base/max/r1','base/lme/noATF','base/all.rel2-max/r1','pair/lme/r3','pair/lme/noATF','pair/lme/fineQ','pair/lme/fineKV','pair/lme/noRelation',
      PA,'pair/max/r1','pair/max/r2','pair/max/avg','pair/max/geo0.5','pair/max/rev0.6','pair/max/rev0.7','pair/max/adaptive','pair/max/dynRev','pair/max/pre-geo0.5','pair/max/pre-rev0.8',SIMPLE,
      'pair/all.rel4-max/rev0.6',RULES['original'],'pair/all.rel4-max/dynRev','pair/all.rel0.5-max/r3','gatelong32/top2/geo0.5',
      'pair/left4right8-max/rev0.6','pair/left4right8.rel4-max/rev0.6','polarity/max/rev0.6','polarity/all.rel4-max/rev0.6','polarity/left4right8-max/rev0.6',
      *[BEST+x for x in ('r1','r2','r3','avg','geo0.5','rev0.5','rev0.6','rev0.7','rev0.8','rev0.9','adaptive','dynRev')],RULES['recall']]
def dump(file,cols,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h);w.writerow(cols);w.writerows(rows)
def line(a):
    return ' / '.join(f'{x:.2f}' for x in a)
def family(k):
    if k.startswith('gate'):return 'gate'
    v,mode,opt=k.split('/')
    if opt in ('noATF','fineQ','fineKV','noRelation','noCarry','uniform','noCompetition','noGRU'):return 'ablation'
    if v in ('pair','base') and mode in ('max','lme'):return 'core'
    return v
def collect(out):
    f=np.load(out/'events.npz');names=f['names'].tolist();M=f['scores']*100;cases=f['cases']
    pos=f['pos'];top=f['top'];ties=f['ties']
    ro=json.loads((out/'cases.json').read_text(encoding='utf-8'));assert len(ro)==75
    groups=cases[:,0].astype(int)
    T=np.stack([M[groups==i].mean(0) for i in range(3)],axis=1)
    A=T.mean(1);D=T-T[0];tr=A-A[0];dmin=D.min((1,2))
    rank=A.mean(1);s0=names.index(N);u=names.index(U)
    strict=(dmin>1e-8); allcols=[f'{s}_{m}' for s in SOURCE for m in METRIC]
    order=np.argsort(-rank,kind='stable')
    rows=[]
    for b in order:
        row=[names[b],family(names[b]),*A[b],*tr[b],rank[b],*T[b].flat,*D[b].flat,dmin[b],int(strict[b]),int((ties[:,b]>1).sum()),int((pos[:,b]==1).sum()),int((pos[:,b]<pos[:,s0]).sum()),int((pos[:,b]>pos[:,s0]).sum())]
        rows.append(row)
    cols=['rule','family',*METRIC,*['d_'+k for k in METRIC],'mean3',*allcols,*['d_'+k for k in allcols],'min_gain','all9_up','ties_first','hits_75','better_rank_75','worse_rank_75']
    dump(out/'grid.csv',cols,rows);dump(out/'selected.csv',cols,[rows[list(order).index(names.index(k))] for k in KEEP])
    print('count',len(names),np.unique(M.transpose((1,0,2)).reshape(len(names),-1),axis=0).shape[0],int(strict.sum()))
    print('best',names[order[0]],line(A[order[0]]))
    # No tuning on held-out row(s) when scoring this fixed grid. Discovery of the grid is post hoc.
    folds=[]
    masks={'all':np.ones(len(names),bool),'normal':np.array([not k.startswith('polarity/') for k in names]),
           'core':np.array([family(k)=='core' for k in names])}
    for label,mask in masks.items():
        chosen=[]
        for g in range(3):
            objective=np.delete(T,g,axis=1).mean((1,2))
            pick=np.argmax(np.where(mask,objective,-np.inf))
            folds.append([label,SOURCE[g],names[pick],*T[pick,g],*D[pick,g]])
            chosen.append(T[pick,g])
        av=np.mean(chosen,axis=0)
        folds.append([label,'macro','(3 choices)',*av,*(av-A[0])])
        print('deletion',label,line(av))
    dump(out/'holdout.csv',['family','omitted_source','rule',*METRIC,*['d_'+k for k in METRIC]],folds)
    for row in folds[:3]:print(row[:3],line(row[3:6]))
    # Average of sub-panels, and per-source maxima, tie-broken by the other two source metrics.
    single=[]
    for i,s in enumerate(SOURCE):
        for m in [0,1,2,3]:
            scores=T[:,i,m] if m<3 else T[:,i].mean(1)
            best=np.lexsort((-T[:,i].mean(1),-scores))[0]
            single.append([s,(METRIC+('mean3',))[m],names[best],*T[best,i]])
    dump(out/'per_source_best.csv',['source','objective','rule',*METRIC],single)
    # Paired descriptive bootstrap. Not a selection-adjusted test.
    rng=np.random.default_rng(17)
    boot=[rng.integers(n,size=(10000,n)) for n in (29,35,11)]
    diff_rows=[]
    pairs=[(k,N) for k in KEEP if k!=N]+[(U,k) for k in KEEP if k not in (N,U)]
    pairs.extend([(SIMPLE,PA),('pair/lme/noATF','pair/lme/r3'),(PA,'pair/lme/r3'),('pair/max/rev0.6',PA),
                  ('pair/all.rel4-max/rev0.7','pair/max/rev0.7'),('pair/max/r2',PA)])
    for a,b in pairs:
        i=names.index(a);j=names.index(b);delta=M[:,i]-M[:,j]
        ci=np.quantile(np.mean([delta[groups==g][arr].mean(1) for g,arr in enumerate(boot)],axis=0),[.025,.975],axis=0)
        row=[a,b,*(A[i]-A[j]),*ci.flat,*[int(np.sum(delta[:,k]*sign>0)) for k in range(3) for sign in (1,-1)]]
        diff_rows.append(row)
        if (a==U and b in [N,BEST+'avg',BEST+'r1',BEST+'r3',DY,'polarity/left4right8-max/rev0.6','pair/left4right8.rel4-max/rev0.6','polarity/all.rel4-max/rev0.6']) or (a==SIMPLE and b==PA):
            print(a,b,line(A[i]-A[j]),line(ci[0]),line(ci[1]),row[-6:])
    dump(out/'paired.csv',['rule','reference',*METRIC,*['lo_'+m for m in METRIC],*['hi_'+m for m in METRIC],*[m+'_'+s for m in METRIC for s in ('win','loss')]],diff_rows)
    detail=[]
    for k in KEEP:
        b=names.index(k)
        for ix,e in enumerate(ro):
            ids=e['candidates']
            detail.append([k,SOURCE[e['i']],e['event'],e['stop']-e['start'],*cases[ix,4:],'|'.join(e['targets']),pos[ix,0],pos[ix,b],*[ids[i] for i in top[ix,b]],*M[ix,b]])
    dump(out/'selected_events.csv',['rule','source','event','length','h','roots','pair_patches','truth','base_rank','rank','top1','top2','top3',*METRIC],detail)
    return names,T,M,ro,folds
if __name__=='__main__':collect(Path(sys.argv[1]) if len(sys.argv)>1 else Path('runs'))
