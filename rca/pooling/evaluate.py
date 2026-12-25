"""Reproduce every score and event diagnosis using only the published tensors and rankings."""
from pathlib import Path, PureWindowsPath
from zipfile import ZipFile
from io import BytesIO
import hashlib, json, csv, math, sys
import numpy as np
from scipy.special import logsumexp, expit
from scipy.stats import binomtest
from rules import infer, physical_weight, recover_rank

A = Path(__file__).resolve().parent
# Self-contained derived inputs. The optional CLI argument can also point to
# the rca/ directory in the original experiment archive.
S = Path(sys.argv[1]).expanduser().resolve() if __name__ in ('__main__','evaluate') and len(sys.argv)>1 else A/'inputs'
B = S/'blocks.zip' if (S/'blocks.zip').is_file() else S.parent/'results'/'rca'/'blocks.zip'
C = ['MSDS-direct', 'SWaT', 'WADI.A2']
MET = ['MRR', 'Hit@1', 'Recall@3']
H = '6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(p, rows):
    with (A/p).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def order(v, t):
    return np.lexsort((t,-v))
def ranks(v, t):
    return np.argsort(order(v,t))+1
def hit_stats(rk,y):
    pos = rk[y]
    return np.array([1/pos.min(),float(pos.min()==1),np.mean(pos<=3)])
def short(s): return str(s).replace('openstack.', '')
def diagnostic(base, bounds, pooled, e, y, t, positions, row):
    w = physical_weight(bounds, base.shape[2])
    # Each patch, then each window. Hash tie order matches official event ranking.
    idx = np.argsort(t)
    rp = (base[:,idx,:]*-1).argsort(axis=1, kind='stable').argsort(axis=1)[:,idx.argsort(),:]+1
    rw = np.stack([ranks(a,t) for a in pooled])
    y_best = rp[:,y,:].min(1)
    true_top3 = (y_best<=3)
    union = (rp<=3).any(axis=(0,2))
    k = int(y.sum())
    u = int(union.sum())
    c = len(y)
    chance = 1-math.comb(c-u,k)/math.comb(c,k)
    instant = 1-math.comb(c-3,k)/math.comb(c,k)
    p = positions['orig']
    a = np.where(y,p,np.inf).argmin()
    n = np.where(~y,p,np.inf).argmin()
    peak = base.max((0,2))
    agg = (logsumexp(base,axis=2)-np.log(base.shape[-1])).max(0)
    src = np.array(e['candidates'])
    lost = peak[a]>peak[n] and agg[a]<agg[n]
    assert (p[y].min()<=3) == (row['orig']<=3)
    if row['orig']==1: tier = 'hit1'
    elif row['orig']<=3: tier = 'near'
    elif (rw[:,y]<=3).any(): tier = 'between_windows'
    elif true_top3.any(): tier = 'within_window'
    else: tier = 'never_top3'
    if base.shape[2]==1: assert np.array_equal(rp[0,:,0], p)
    row.update(candidates=c, positives=k, windows=len(base), patches=base.shape[2],
               targets='|'.join(map(short,src[y])), representative=short(src[a]), rival=short(src[n]),
               bestpatch=int(y_best.min()), bestwindow=int(rw[:,y].min()), anytop3=int(true_top3.any()),
               union_size=u, chance_any=chance, dwell=float(np.sum(w*true_top3)), chance_dwell=instant,
               dwell1=float(np.sum(w*(y_best==1))), null_dwell1=k/c,
               loss_target=peak[a]-agg[a], loss_rival=peak[n]-agg[n], flipped=int(lost),
               peak_gap=peak[a]-peak[n], final_gap=agg[a]-agg[n], tier=tier,
               paired_top=short(src[positions['paired'].argmin()]), onset_top=short(src[positions['onset'].argmin()]))
    return row

def replay():
    for item in json.loads((A/'LOCK.json').read_text(encoding='utf-8-sig')):
        assert sha(A/PureWindowsPath(item['Path']).name) == item['Hash'].lower()
    roster = json.loads((S/'roster.json').read_bytes())
    report = json.loads((S/'report.json').read_bytes())
    assert report['sha']==H
    assert [len(a) for a in roster]==[29,35,11]
    full, event_rows, per_channel, scores, hist = {}, [], [], {}, {}
    audit = {p.name:sha(p) for p in (B,S/'roster.json',S/'report.json',S/'rankings.npz',A/'PLAN.md',A/'rules.py',A/'evaluate.py')}
    original = json.loads((A/'original_hashes.json').read_bytes())
    for name, digest in original.items():
        if name != 'evaluate.py':
            assert audit[name] == digest, name
    with np.load(S/'rankings.npz',allow_pickle=False) as bank, ZipFile(B) as zipf:
        for i, group in enumerate(roster):
            for j,e in enumerate(group):
                def get(key): return bank[f'{i}_{j}_{key}'].astype(float)
                blocks = {}
                for kind in ('base','boundary','diff','short'):
                    with np.load(BytesIO(zipf.read(f'blocks/{kind}-{i}-{j:02d}.npz')),allow_pickle=False) as f:
                        assert str(f['sha'])==H
                        z=f['block'].astype(float)
                        l=f['logit'].astype(float)
                        bounds=f['bounds']
                        assert np.isfinite(z).all()
                        np.testing.assert_allclose(logsumexp(z,axis=2)-np.log(z.shape[-1]),l,atol=5e-6,rtol=0)
                        blocks[kind]=(z,l,bounds)
                base, pooled, bounds = blocks['base']
                n = int(bounds[:,1].max()-bounds[0,0])
                h = min(n,256)
                for key in ('boundary','diff','short'):
                    np.testing.assert_array_equal(blocks[key][2]-bounds[0,0],[[-(h if key=='short' else 256),h]])
                orig = get('orig')
                np.testing.assert_allclose(orig,expit(pooled).max(0),atol=1e-6,rtol=0)
                sym = blocks['short'][1][0]
                np.testing.assert_array_equal(sym,get('sym'))
                rarity = recover_rank(orig,get('bridge'))
                result = infer(orig,sym,rarity,base,bounds,blocks['boundary'][0],blocks['diff'][0])
                np.testing.assert_allclose(result['paired'],get('paired'),rtol=0,atol=1e-12)
                # Historical votes used log1p; retain original floating-point tie resolution.
                result['paired']=get('paired')
                np.testing.assert_array_equal(result['peak'],get('peak'))
                # Labels and identifiers enter only for evaluation and protocol tie resolution.
                y = np.isin(e['candidates'],e['targets'])
                assert y.sum()==len(e['targets'])
                t = [hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in e['candidates']]
                row = dict(source=C[i],event=e['event'],index=j,length=n)
                positions={}
                for rule,v in result.items():
                    assert np.isfinite(v).all() and len(v)==len(y)
                    r = ranks(v,t)
                    positions[rule]=r
                    full.setdefault(rule,[[],[],[]])[i].append(hit_stats(r,y))
                    row[rule]=int(r[y].min())
                    scores[f'{i}_{j}_{rule}']=v
                for q,label in enumerate(e['candidates']):
                    per_channel.append(dict(source=C[i],event=e['event'],candidate=label,positive=int(y[q]),**{key:int(r[q]) for key,r in positions.items()}))
                event_rows.append(diagnostic(base,bounds,pooled,e,y,t,positions,row))
        assert len(event_rows)==75 and sum(e['windows'] for e in event_rows)==420
        for rule in ('orig','paired','peak'):
            np.testing.assert_allclose([np.mean(ds,axis=0) for ds in full[rule]],report['metrics'][rule][:3],atol=1e-12,rtol=0)
    write_csv('events.csv', event_rows)
    write_csv('channel_ranks.csv', per_channel)
    np.savez_compressed(A/'scores.npz',**scores)
    (A/'hashes.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return {r:[np.array(ds) for ds in v] for r,v in full.items()}

def summary(full):
    rows, pairs = [], []
    for method, groups in full.items():
        mean = np.array([g.mean(0) for g in groups])
        for src, a in zip(C+['macro'],[*mean,mean.mean(0)]):
            rows.append(dict(rule=method,source=src,**dict(zip(MET,a))))
        for ref in ('paired','orig'):
            if ref==method: continue
            rng = np.random.default_rng(17)
            diff = [a-b for a,b in zip(groups,full[ref])]
            boot=np.mean([d[rng.integers(0,len(d),(10000,len(d)))].mean(1) for d in diff],axis=0)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            delta=np.mean([d.mean(0) for d in diff],axis=0)
            all_d=np.concatenate(diff)
            for k,col in enumerate(MET):
                win=int((all_d[:,k]>0).sum())
                loss=int((all_d[:,k]<0).sum())
                pairs.append(dict(rule=method,ref=ref,metric=col,macro_delta=delta[k],lo=lo[k],hi=hi[k],wins=win,ties=75-win-loss,losses=loss,
                                  event_sign_p=binomtest(win,win+loss,.5).pvalue if win+loss else 1.,
                                  **{f'exclude_{C[i]}':np.mean([d.mean(0)[k] for j,d in enumerate(diff) if j!=i]) for i in range(3)}))
        print(f'{method:18s}', np.round(mean.mean(0)*100,2), np.round(mean[:,0]*100,2))
    write_csv('metrics.csv',rows)
    write_csv('paired_deltas.csv',pairs)

if __name__=='__main__':
    summary(replay())
