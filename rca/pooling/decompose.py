"""Check which change matters. Run after evaluate.py."""
from evaluate import (A,S,B,C,MET,sha,PureWindowsPath,write_csv,physical_weight,
                      np,math,json,hashlib,ZipFile,BytesIO,ranks,hit_stats,csv)
from mechanisms import factorial
for item in json.loads((A/'LOCK2.json').read_text(encoding='utf-8-sig')):
    assert sha(A/PureWindowsPath(item['Path']).name)==item['Hash'].lower()
roster=json.loads((S/'roster.json').read_bytes())
data, rows = {}, []
with ZipFile(B) as f, np.load(A/'scores.npz', allow_pickle=False) as bank:
    for i,group in enumerate(roster):
        for j,e in enumerate(group):
            with np.load(BytesIO(f.read(f'blocks/base-{i}-{j:02d}.npz')),allow_pickle=False) as z:
                base=z['block'].astype(float)
                bounds=z['bounds']
            features=factorial(base)
            y=np.isin(e['candidates'],e['targets'])
            t=[hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in e['candidates']]
            row=dict(source=C[i],event=e['event'],index=j)
            out={}
            for key,v in features.items():
                r=ranks(v,t)
                if key=='raw_lme':
                    np.testing.assert_array_equal(r,ranks(bank[f'{i}_{j}_orig'],t))
                if key=='centred_scan':
                    np.testing.assert_array_equal(v,bank[f'{i}_{j}_event_scan'])
                out[key]=hit_stats(r,y)
                row[key]=int(r[y].min())
            for key in ('paired','history_weighted'):
                out[key]=hit_stats(ranks(bank[f'{i}_{j}_{key}'],t),y)
            subset='multiple' if y.sum()>1 else 'single'
            row['target_count']=int(y.sum())
            for key,vec in out.items(): data.setdefault(key,[[],[],[]])[i].append(vec)
            if row['raw_lme']>3:
                # Condition on the observed event-level top three having no target.
                avail=ranks(features['raw_lme'],t)>3
                n,k=int(avail.sum()),int(y.sum())
                idx=np.argsort(t)
                rp=(-base[:,idx,:]).argsort(axis=1,kind='stable').argsort(axis=1)[:,idx.argsort(),:]+1
                possible=(rp[:,avail,:]<=3)
                w=physical_weight(bounds,base.shape[2])
                chance=lambda m: 1-math.comb(n-int(m),k)/math.comb(n,k)
                row['chance_ever_if_miss']=chance(possible.any(axis=(0,2)).sum())
                row['chance_dwell_if_miss']=float((w*np.vectorize(chance)(possible.sum(axis=1))).sum())
            else:
                row['chance_ever_if_miss']=row['chance_dwell_if_miss']=''
            rows.append(row)
write_csv('mechanism_events.csv',rows)
target_counts=np.array([r['target_count'] for r in rows])
for k in data:data[k]=[np.array(a) for a in data[k]]
table=[]
for key,parts in data.items():
    macro=np.mean([v.mean(0) for v in parts],0)
    for src, means in zip(C+['macro','one_target','many_targets'], [*[x.mean(0) for x in parts], macro,*[np.concatenate(parts)[mask].mean(0) for mask in (target_counts==1,target_counts>1)]]):
        table.append(dict(rule=key,source=src,**dict(zip(MET,means))))
    print(key, np.round(100*macro,2), np.round(100*np.concatenate(parts)[target_counts>1].mean(0),2))
write_csv('mechanism.csv',table)
deltas=[]
def compare(tag,g):
    rng=np.random.default_rng(17)
    lo,hi=np.quantile(np.mean([d[rng.integers(0,len(d),(10000,len(d)))].mean(1) for d in g],0),[.025,.975],axis=0)
    mean=np.mean([v.mean(0) for v in g],0)
    print(tag,np.round(np.array([mean,lo,hi])*100,2).T.tolist())
    for ix,k in enumerate(MET):
        d=np.concatenate(g)[:,ix]
        deltas.append(dict(comparison=tag,metric=k,delta=mean[ix],lo=lo[ix],hi=hi[ix],wins=int((d>0).sum()),losses=int((d<0).sum())))
for a,b in (('centred_lme','raw_lme'),('raw_scan','raw_lme'),('centred_scan','raw_lme'),('centred_scan','centred_lme'),('centred_scan','raw_scan')):
    compare(a+' - '+b,[x-y for x,y in zip(data[a],data[b])])
compare('interaction',[a-b-c+d for a,b,c,d in zip(*[data[k] for k in ('centred_scan','raw_scan','centred_lme','raw_lme')])])
write_csv('mechanism_deltas.csv',deltas)
print('chance given orig outside Top3', [np.mean([r[k] for r in rows if r[k]!='']) for k in ('chance_ever_if_miss','chance_dwell_if_miss')])
print('target count',np.unique(target_counts,return_counts=True))
