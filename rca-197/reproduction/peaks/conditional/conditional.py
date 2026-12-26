"""P0-only diagnostic: freeze the winner, rerank every remaining channel. Python + NumPy/SciPy + handoff app."""
from pathlib import Path
import csv, hashlib, json, os, sys
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy.special import logsumexp

OUT=Path(__file__).resolve().parent
PKG=OUT.parents[1]/'MRTRACE_RCA'
LOCAL=Path(os.environ.get('RCA_LOCAL_ROOT',PKG/'local')).resolve()
CACHE=LOCAL/'cache'
sys.path.insert(0,str(PKG))
from app import experiment as ref
from app.collect import packs
from app.plan import JOBS

ARMS=('pair','polarity','pair_noATF','polarity_noATF')
NAMES=('fixed','second','raw1','recalc','rankmean')
SOURCES=ref.SOURCES
MET=('MRR','Hit1','Recall3')
SPECS=[('4x8',m,'max',w) for m,w in [('lse4','ema60'),('second','avg'),('raw','r1')]]
W=np.array([.60,.24,.16])[:,None]

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def tie_order(release,recording,channels):
    return np.argsort([hashlib.sha256(f'{release}|{recording}|{c}'.encode()).hexdigest() for c in channels])

def lse_score(x):
    centered=x-logsumexp(4.*x,axis=1,keepdims=True)/4.
    return (W*centered.max(axis=2)).sum(axis=0)

def rerank(z,h,tie):
    """Only unlabeled logits, boundary coordinate and canonical tie priority are accepted."""
    x=ref.crop(z,h,'4x8')[0]
    n=len(tie)
    assert x.shape[:2]==(3,n) and n>=4 and np.isfinite(x).all()
    fixed,second,raw1=ref.vectors(z,h,SPECS)
    np.testing.assert_allclose(fixed,lse_score(x),atol=1e-13,rtol=0)
    second_check=(x-np.partition(x,-2,axis=1)[:,[-2],:]).max(axis=2).mean(axis=0)
    np.testing.assert_allclose(second,second_check,atol=1e-13,rtol=0)
    np.testing.assert_array_equal(raw1,x[0].max(axis=1))
    primary=tie[np.argsort(-fixed[tie],kind='stable')]
    leader=int(primary[0])
    rest=tie[tie!=leader]
    def anchored(score):
        return np.r_[leader,rest[np.argsort(-score[rest],kind='stable')]]
    a=anchored(second)
    b=anchored(raw1)
    # Recompute the normalization on the surviving channels without another encoder pass.
    # Preserve the original reduction order, and use tie priority only for exact equal scores.
    live=np.ones(n,dtype=bool);live[leader]=False
    rec=[leader];picked=np.full(n,np.nan);picked[leader]=fixed[leader]
    first_recalculation=np.full(n,np.nan)
    multiplicity=np.zeros(n,dtype=int)
    multiplicity[leader]=int(np.sum(fixed==fixed[leader]))
    while len(rec)<n:
        ids=np.flatnonzero(live)
        step=np.full(n,-np.inf)
        if ids.size==1:
            step[ids[0]]=0.  # logsumexp over a singleton equals the logit
        else:
            step[ids]=lse_score(np.take(x,ids,axis=1))
        if len(rec)==1:
            first_recalculation[ids]=step[ids]
            assert (step[ids]>=fixed[ids]-1e-12).all()
        j=int(tie[np.argmax(step[tie])])
        picked[j]=step[j];multiplicity[j]=int(np.sum(step==step[j]))
        assert live[j]
        rec.append(j);live[j]=False
    c=np.asarray(rec)
    # Exact integer sum has the same ordering as the arithmetic mean of ranks.
    rank_sum=sum(1+np.argsort(o) for o in (a,b,c))
    d=anchored(-rank_sum)
    orders=np.stack([primary,a,b,c,d])
    assert np.all(orders[:,0]==leader)
    assert np.all(np.sort(orders,axis=1)==np.arange(n)[None,:])
    diag=dict(fixed_score=fixed,second_score=second,raw1_score=raw1,
        recalc_after_first=first_recalculation,recalc_when_selected=picked,
        recalc_top_ties=multiplicity,mean_rank=rank_sum/3.)
    return orders,diag

def measure(orders,channels,targets):
    y=np.isin(channels,targets)
    assert y.any() and int(y.sum())==len(targets)
    ranked=y[orders]
    first=np.argmax(ranked,axis=1)+1
    scores=np.stack([100/first,100.*(first==1),100.*ranked[:,:3].sum(axis=1)/y.sum()],axis=1)
    return scores,first,y

def run_arm(arm,events,all_events,channel_table,targets):
    path=LOCAL/'scores/pilot'/arm/'events.npz'
    with np.load(path,allow_pickle=False) as f:
        pilot=dict(f)
    methods=[list(pilot['keys']).index('/'.join((arm,*s))) for s in SPECS]
    ix=methods[0]
    measures=[]
    for i,(e,d,z) in enumerate(packs(CACHE,JOBS[arm],events)):
        h=min(256,e['start'],e['stop']-e['start'])
        assert z.shape==(1,3,len(e['candidates']),(2*h+7)//8)
        assert int(d['anchor'])==e['start'] and np.array_equal(d['bounds'],[[e['start']-h,e['start']+h]])
        tie=tie_order(e['release'],e['recording'],e['candidates'])
        orders,diag=rerank(z,h,tie)
        # Labels enter only here, after full permutations have been committed in memory.
        labels=e['targets'];channels=np.asarray(e['candidates'])
        scores,first,y=measure(orders,channels,labels)
        ranks=1+np.argsort(orders,axis=1)
        assert pilot['events'][i]==ref.uid(e)
        np.testing.assert_allclose(scores[0],pilot['scores'][i,ix],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(orders[0,:3],pilot['top'][i,ix])
        assert first[0]==pilot['rank'][i,ix] and np.all(scores[:,1]==scores[0,1])
        # All fixed rules must match the independent pilot's top 3 before anchoring.
        for key,m in zip(('fixed_score','second_score','raw1_score'),methods):
            native=tie[np.argsort(-diag[key][tie],kind='stable')]
            np.testing.assert_array_equal(native[:3],pilot['top'][i,m])
        # An artificial integer utility from complete ranks verifies evaluator semantics without labels in inference.
        official,top,fr,_,_=ref.evaluate(-ranks,e)
        np.testing.assert_allclose(official,scores,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(top,orders[:,:3])
        np.testing.assert_array_equal(fr,first)
        measures.append(scores)
        common=dict(arm=arm,source=SOURCES[e['i']],event=e['event'],uid=ref.uid(e),n_targets=len(labels))
        for j,c in enumerate(channels):
            detail={**common,'candidate':c,'target':int(y[j]),
                **{name+'_rank':int(ranks[k,j]) for k,name in enumerate(NAMES)},
                **{key:v[j] if np.isfinite(v[j]) else '' for key,v in diag.items()}}
            channel_table.append(detail)
            if y[j]:targets.append(detail)
        for k,name in enumerate(NAMES):
            prev=(ranks[0]<=3)&y;now=(ranks[k]<=3)&y
            all_events.append({**common,'method':name,'targets':'|'.join(labels),
               'top3':'|'.join(channels[orders[k,:3]]),'first_target_rank':first[k],
               'top3_found':int(now.sum()),'entered':'|'.join(channels[now&~prev]),
               'exited':'|'.join(channels[prev&~now]),'top3_set_changed':int(set(orders[0,:3])!=set(orders[k,:3])),
               **dict(zip(MET,scores[k])),**dict(zip(('delta_'+m for m in MET),scores[k]-scores[0]))})
    print('Verified',arm,len(measures),flush=True)
    return np.stack(measures)

def summarize(blocks,events,all_events):
    by_source=[];paired=[];nine=[];stats={}
    src=np.array([e['i'] for e in events])
    counts=np.array([len(e['targets']) for e in events])
    parts={'all':counts>=1,'single':counts==1,'multi':counts>1}
    assert [int(x.sum()) for x in parts.values()]==[75,56,19]
    for arm,x in blocks.items():
        for label,mask in parts.items():
            groups=[np.flatnonzero(mask&(src==i)) for i in range(3)]
            g=np.stack([x[ids].mean(axis=0) for ids in groups])
            macro=g.mean(axis=0)
            delta=x-x[:,[0]]
            rng=np.random.default_rng(17)
            # Resample whole events within each source, keeping variants paired.
            boot=np.zeros((10000,len(NAMES),len(MET)))
            for ids in groups:
                # Multinomial multiplicities avoid allocating a replication * events * rules buffer.
                choices=rng.integers(len(ids),size=(10000,len(ids)))
                weights=np.column_stack([(choices==i).sum(axis=1) for i in range(len(ids))])/float(len(ids))
                boot+=(weights@delta[ids].reshape(len(ids),-1)).reshape(boot.shape)/3
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for k,method in enumerate(NAMES):
                main=dict(arm=arm,method=method,subset=label)
                selected=[e for e in all_events if e['arm']==arm and e['method']==method and
                    (label=='all' or (label=='single')==(e['n_targets']==1))]
                assert len(selected)==int(mask.sum())
                for origin,ids,arr in [*zip(SOURCES,groups,g),('macro',np.flatnonzero(mask),macro)]:
                    data=[e for e in selected if origin=='macro' or e['source']==origin]
                    assert len(data)==len(ids)
                    row={**main,'source':origin,'n':len(ids),**dict(zip(MET,arr[k])),
                      **dict(zip(('delta_'+m for m in MET),arr[k]-arr[0])),
                      'found':sum(e['top3_found'] for e in data),'targets':sum(e['n_targets'] for e in data),
                      'top3_set_changed':sum(e['top3_set_changed'] for e in data),
                      'enter':sum(len(e['entered'].split('|')) for e in data if e['entered']),
                      'exit':sum(len(e['exited'].split('|')) for e in data if e['exited'])}
                    by_source.append(row)
                dif=g[:,k]-g[:,0]
                wins=int((dif>1e-10).sum());losses=int((dif< -1e-10).sum())
                check={**main,'won':wins,'tied':9-wins-losses,'lost':losses,'no_decline':int(losses==0),
                    **{s+'_'+m+'_delta':dif[i,j] for i,s in enumerate(SOURCES) for j,m in enumerate(MET)}}
                nine.append(check)
                stats[arm,method,label]=row,check
                for j,m in enumerate(MET):
                    dif_event=delta[mask,k,j]
                    paired.append({**main,'metric':m,'delta':macro[k,j]-macro[0,j],'lo_95':lo[k,j],'hi_95':hi[k,j],
                      'event_wins':int((dif_event>1e-10).sum()),'event_ties':int((np.abs(dif_event)<=1e-10).sum()),
                      'event_losses':int((dif_event< -1e-10).sum())})
    return by_source,paired,nine,stats

def main():
    runtime=json.loads((CACHE/'runtime.json').read_bytes())
    assert runtime['weight'] in (ref.PUBLIC,ref.TRAINING)
    events=ref.roster()
    all_events=[];channel_table=[];targets=[]
    blocks={arm:run_arm(arm,events,all_events,channel_table,targets) for arm in ARMS}
    assert len(all_events)==1500 and len(targets)==408
    by_source,paired,nine,stats=summarize(blocks,events,all_events)
    for name,rows in [('events',all_events),('channels',channel_table),('targets',targets),
                      ('source_macro',by_source),('paired',paired),('consistency',nine)]:
        write(name+'.csv',rows)
    audit={'script':ref.sha(Path(__file__)),'runtime':ref.sha(CACHE/'runtime.json'),'weight':runtime['weight'],
           'input_archive':ref.sha(ref.RECORD),'pilot_sha256':{a:ref.sha(LOCAL/'scores/pilot'/a/'events.npz') for a in ARMS},
           'events':len(all_events),'targets':len(targets),'channels':len(channel_table),'seed':17,'reps':10000,
           'checks':['runtime signature, recipe and input geometry','three score formulas and unanchored pilot top 3',
             'ranking permutations, unchanged winner and Hit@1','official runner on all ranks, metrics, first target, and top 3']}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print('PASS',len(all_events),'event-methods',len(channel_table),'channels')
if __name__=='__main__':main()
