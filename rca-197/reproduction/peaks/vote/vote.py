"""Six prespecified P0 single-window votes and A comparator. Run with project Python, -B."""
from pathlib import Path
import csv, hashlib, json, os, sys
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy.stats import rankdata
from scipy.special import logsumexp

OUT=Path(__file__).resolve().parent
PKG=OUT.parents[1]/'MRTRACE_RCA'
LOCAL=Path(os.environ.get('RCA_LOCAL_ROOT',PKG/'local')).resolve()
CACHE=LOCAL/'cache'
sys.path.insert(0,str(PKG))
from app import experiment as ref
from app.collect import packs
from app.plan import JOBS

ARMS=('polarity','pair','polarity_noATF','pair_noATF')
VOTES=('BC','majority','unanimous')
TAILS=('A','product')
NAMES=['A']+[v+'_'+tail for v in VOTES for tail in TAILS]
SOURCES=ref.SOURCES
MET=('MRR','Hit1','Recall3')
KEYS=('A','B','C','L1','L2','L3')
SPECS=[('4x8',m,'max',w) for m,w in [('lse4','ema60'),('second','avg'),('raw','r1'),
                                            ('lse4','r1'),('lse4','r2'),('lse4','r3')]]

def write(name,rows):
    assert rows
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def tie_order(release,recording,channels):
    return np.argsort([hashlib.sha256(f'{release}|{recording}|{c}'.encode()).hexdigest() for c in channels])

def cast(leaders,n_top):
    """No label-based inputs. Ties in any required vote veto that decision."""
    a,b,c=map(int,leaders[:3])
    l=leaders[3:]
    status={}
    if (n_top[1:3]>1).any():status['BC']=(a,'tie')
    elif b==c:status['BC']=(b,'pass')
    else:status['BC']=(a,'disagree')
    value,counts=np.unique(l,return_counts=True)
    for rule,q in [('majority',2),('unanimous',3)]:
        if (n_top[3:]>1).any():status[rule]=(a,'tie')
        elif counts.max()>=q:status[rule]=(int(value[counts.argmax()]),'pass')
        else:status[rule]=(a,'disagree')
    return status

def smoke():
    f=np.ones(6,dtype=int)
    winners=np.array([0,2,2,1,2,1])
    assert cast(winners,f)=={'BC':(2,'pass'),'majority':(1,'pass'),'unanimous':(0,'disagree')}
    assert cast(winners,np.array([1,2,1,1,1,2]))=={v:(0,'tie') for v in VOTES}
    assert cast(np.array([0,1,2,0,1,2]),f)=={v:(0,'disagree') for v in VOTES}
    assert cast(np.array([0,0,0,0,0,0]),f)=={v:(0,'pass') for v in VOTES}
    assert np.array_equal(rankdata(-np.array([4,2,2,1]),method='average'),[1,2.5,2.5,4])

def read(z,h,tie):
    scores=ref.vectors(z,h,SPECS)
    x=ref.crop(z,h,'4x8')[0]
    l=(x-logsumexp(x*4,axis=1,keepdims=True)/4).max(axis=2)
    b=(x-np.partition(x,-2,axis=1)[:,[-2],:]).max(axis=2).mean(axis=0)
    manual=np.vstack([np.array([.60,.24,.16])@l,b,x[0].max(axis=1),l])
    np.testing.assert_allclose(scores,manual,atol=1e-13,rtol=0)
    native=tie[np.argsort(-scores[:,tie],kind='stable',axis=1)]
    leaders=native[:,0]
    n_top=(scores==scores.max(axis=1,keepdims=True)).sum(axis=1)
    decisions=cast(leaders,n_top)
    # The positive weighted average has the same argmax as unanimous strict winners.
    assert decisions['unanimous'][0]==leaders[0]
    ranks=rankdata(-scores[1:3],method='average',axis=1)
    product=ranks[0]*ranks[1]
    byprod=tie[np.argsort(product[tie],kind='stable')]
    orders=[native[0]]
    for vote in VOTES:
        leader=decisions[vote][0]
        for t in (native[0],byprod):
            orders.append(np.r_[leader,t[t!=leader]])
    orders=np.stack(orders)
    assert np.all(np.sort(orders,axis=1)==np.arange(len(tie)))
    assert np.array_equal(orders[-2],orders[0])
    assert np.array_equal(orders[1::2,0],orders[2::2,0])
    return orders,native,decisions,n_top,product,ranks,scores

def run_arm(arm,events,event_rows,decisions,table):
    pilot=LOCAL/'scores/pilot'/arm/'events.npz'
    with np.load(pilot,allow_pickle=False) as p:official=dict(p)
    ids=[list(official['keys']).index('/'.join([arm,*s])) for s in SPECS]
    measures=[]
    for i,(e,d,z) in enumerate(packs(CACHE,JOBS[arm],events)):
        channels=np.asarray(e['candidates'])
        h=min(256,e['start'],e['stop']-e['start'])
        assert int(d['anchor'])==e['start'] and np.array_equal(d['bounds'],[[e['start']-h,e['start']+h]])
        assert z.shape==(1,3,len(channels),(2*h+7)//8)
        order,native,status,ntop,prod,rbc,scores=read(z,h,tie_order(e['release'],e['recording'],channels))
        # Ground truth is not supplied to read() or cast().
        y=np.isin(channels,e['targets']); ranks=1+np.argsort(order,axis=1)
        met,top,first,_,_=ref.evaluate(-ranks,e)
        assert official['events'][i]==ref.uid(e)
        np.testing.assert_array_equal(native[:,:3],official['top'][i,ids])
        np.testing.assert_array_equal(ntop,official['ties'][i,ids])
        np.testing.assert_array_equal(met[0],official['scores'][i,ids[0]])
        np.testing.assert_array_equal(top,order[:,:3])
        np.testing.assert_array_equal(first,ranks[:,y].min(axis=1))
        np.testing.assert_allclose(met,np.stack([100/first,100.*y[order[:,0]],100.*y[order[:,:3]].mean(axis=1)*3/y.sum()],axis=1),atol=1e-12,rtol=0)
        measures.append(met)
        meta=dict(arm=arm,source=SOURCES[e['i']],uid=ref.uid(e),event=e['event'],n_targets=int(y.sum()),targets='|'.join(e['targets']))
        a=order[0,0]
        for j,c in enumerate(channels):
            table.append({**meta,'candidate':c,'target':int(y[j]),'rank_B':rbc[0,j],'rank_C':rbc[1,j],'rank_product':prod[j],
               **{key+'_score':scores[k,j] for k,key in enumerate(KEYS)},
               **{name+'_rank':ranks[k,j] for k,name in enumerate(NAMES)}})
        for vi,v in enumerate(VOTES):
            choice,reason=status[v]
            outcome=('unchanged' if choice==a else
                     ('hit_to_miss' if y[a] and not y[choice] else 'miss_to_hit' if y[choice] and not y[a] else
                      'hit_to_hit' if y[choice] else 'miss_to_miss'))
            decisions.append({**meta,'vote':v,'reason':reason,'changed':int(choice!=a),'outcome':outcome,
                              'chosen':channels[choice],'original_rank':int(ranks[0,choice]),
                              **{key:channels[native[k,0]] for k,key in enumerate(KEYS)},
                              **{key+'_tie_size':int(ntop[k]) for k,key in enumerate(KEYS)}})
            assert order[vi*2+1,0]==order[vi*2+2,0]==choice
        for k,name in enumerate(NAMES):
            now=(ranks[k]<=3)&y;was=(ranks[0]<=3)&y
            event_rows.append({**meta,'rule':name,'first':channels[order[k,0]],'top3':'|'.join(channels[order[k,:3]]),
                 'first_target_rank':first[k],'first_changed':int(a!=order[k,0]),'recalled':int(now.sum()),
                 'entered':'|'.join(channels[now&~was]),'exited':'|'.join(channels[was&~now]),
                 **dict(zip(MET,met[k])),**dict(zip(('delta_'+m for m in MET),met[k]-met[0]))})
    print('Checked',arm,len(measures),'events',flush=True)
    return np.stack(measures)

def summarize(blocks,events,decisions):
    groups=[np.arange(29),np.arange(29,64),np.arange(64,75)]
    assert [int(e['i']) for e in events]==[0]*29+[1]*35+[2]*11
    summary=[];pairs=[];counts=[]
    for arm,x in blocks.items():
        delta=x-x[:,[0]]
        assert np.array_equal(delta[:,1::2,1],delta[:,2::2,1])
        g=np.stack([x[ids].mean(axis=0) for ids in groups])
        macro=g.mean(axis=0)
        for origin,ids,t in [*zip(SOURCES,groups,g),('macro',np.arange(75),macro)]:
            for j,name in enumerate(NAMES):
                summary.append(dict(arm=arm,rule=name,source=origin,n=len(ids),**dict(zip(MET,t[j])),
                    **dict(zip(('delta_'+m for m in MET),t[j]-t[0]))))
            for v in VOTES:
                r=[d for d in decisions if d['vote']==v and d['arm']==arm and (d['source']==origin or origin=='macro')]
                assert len(r)==len(ids)
                counts.append(dict(arm=arm,vote=v,source='all' if origin=='macro' else origin,n=len(r),
                   approved=sum(t['reason']=='pass' for t in r),tie_veto=sum(t['reason']=='tie' for t in r),
                   disagree=sum(t['reason']=='disagree' for t in r),changed=sum(t['changed'] for t in r),
                   **{k:sum(t['outcome']==k for t in r) for k in ['hit_to_miss','miss_to_hit','hit_to_hit','miss_to_miss']}))
        for j,name in enumerate(NAMES[1:],1):
            diff=g[:,j]-g[:,0]
            ci=ref.paired(delta[:,j],seed=17,reps=10000)
            for k,m in enumerate(MET):
                x1=delta[:,j,k]
                pairs.append(dict(arm=arm,rule=name,metric=m,delta=macro[j,k]-macro[0,k],
                 lo95=ci[0,k],hi95=ci[1,k],event_win=int((x1>1e-10).sum()),event_tie=int((abs(x1)<=1e-10).sum()),
                 event_loss=int((x1< -1e-10).sum()),nine_win=int((diff>1e-10).sum()),
                 nine_tie=int((abs(diff)<=1e-10).sum()),nine_loss=int((diff< -1e-10).sum())))
    return summary,pairs,counts

def main():
    smoke()
    runtime=json.loads((CACHE/'runtime.json').read_bytes())
    assert runtime['weight'] in (ref.PUBLIC,ref.TRAINING)
    events=ref.roster()
    rows=[];decisions=[];table=[]
    blocks={a:run_arm(a,events,rows,decisions,table) for a in ARMS}
    assert len(rows)==2100 and len(decisions)==900 and len(table)==13480
    summary,pairs,counts=summarize(blocks,events,decisions)
    changes=[d for d in decisions if d['changed']]
    for name,data in [('events',rows),('votes',decisions),('changes',changes),('channels',table),
                      ('source_macro',summary),('paired',pairs),('first_changes',counts)]:
        write(name+'.csv',data)
    audit=dict(script=ref.sha(Path(__file__)),weight=runtime['weight'],cache_receipt=ref.sha(CACHE/'runtime.json'),
        archive=ref.sha(ref.RECORD),scores={a:ref.sha(LOCAL/'scores/pilot'/a/'events.npz') for a in ARMS},
        event_rule_rows=len(rows),decisions=len(decisions),changes=len(changes),seed=17,reps=10000,
        checks=['tie veto / abstention and rank averaging tests','runtime signature and recipes',
         'all 6 primitive scores versus independent formulas and pilot top-3 and ties',
         'strict unanimity must preserve A','permutation, full first-root rank, metrics, official evaluator'])
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print('PASS',len(rows),'event scores',len(changes),'first changes')
if __name__=='__main__':main()
