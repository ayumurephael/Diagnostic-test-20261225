"""P0 diagnostic stage. Run python -B analyze.py [--archive] from any directory.
Reads frozen model patches, never the original measurement arrays or the GPU.
Writes only within this script's directory. Supports Python 3.12, NumPy and SciPy.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, zipfile
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.special import logsumexp

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--archive', action='store_true', help='Run a two-arm check with the supplied full-ATF archive only')
ap.add_argument('--package', type=Path, default=HERE.parent/'MRTRACE_RCA')
ap.add_argument('--cache', type=Path)
args = ap.parse_args()
sys.path.insert(0, str(args.package.resolve()))
from app import experiment as ref
from app.plan import JOBS
from app.collect import packs

OUT = HERE/('archive_check' if args.archive else 'p0')
CACHE = args.cache or (Path(os.environ.get('RCA_LOCAL_ROOT', args.package/'local')).resolve()/'cache')
ARMS = ['pair','polarity'] + ([] if args.archive else ['pair_noATF','polarity_noATF'])
CAL = ('raw','lse4','second','max')
WEIGHTS = {'ema60': np.array([.60,.24,.16]), 'avg': np.full(3,1/3)}
PRIMARY = ('lse4/ema60','second/avg')
RULES = [f'{m}/{w}' for m in CAL for w in WEIGHTS]
SPEC = [('4x8',m,'max',w) for m in CAL for w in WEIGHTS]
PANELS = ('MSDS','SWaT','WADI.A2')
MET = ['MRR','Hit1','Recall3']
OUT.mkdir(exist_ok=True)

def write_csv(name,rows):
    assert len(rows)>0, name
    with (OUT/name).open('w', encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def source(arm,events):
    if args.archive:
        with zipfile.ZipFile(ref.RECORD) as z:
            for e in events:
                d=ref.read(z,e,arm)
                d['anchor']=e['start']
                yield e,d,ref.getz(d)
    else:
        yield from packs(CACHE,JOBS[arm],events)
def rounded_metrics(v,y,tie):
    rounded=np.round(v,12)
    o=tie[np.argsort(-rounded[tie],kind='stable')]
    ranks=np.flatnonzero(y[o])+1
    return [100/ranks[0],100*(ranks[0]==1),100*np.mean(ranks<=3)]
def uniform_metrics(v,y,order):
    # Exact expectation under a uniform permutation within each tied-score group.
    t=int(y.sum()); n=len(v)
    pos=np.empty(n,int);pos[order]=np.arange(1,n+1)
    scores=v[order]
    lo=np.searchsorted(-scores,-v,side='left')+1
    hi=np.searchsorted(-scores,-v,side='right')
    p3=np.clip((4-lo)/(hi-lo+1),0.,1.)
    first=int(np.flatnonzero(y[order])[0]); left=int(lo[order[first]]); right=int(hi[order[first]])
    num=right-left+1
    roots=int(y[order[left-1:right]].sum())
    assert roots>0
    err=sum(math.comb(num-j-1,roots-1)/math.comb(num,roots)/(left+j)
            for j in range(num-roots+1))
    prob1=float(roots/num) if left==1 else 0.
    # At K=3 only the boundary group can be partially included.
    k=min(3,n)
    edge=v[order[k-1]]; certain=int((y&(v>edge)).sum())
    remaining=k-int((v>edge).sum()); z=(v==edge)
    from_group=int((y&z).sum())
    min3=certain+max(0,remaining-int(z.sum())+from_group)
    max3=certain+min(remaining,from_group)
    raw=[1/(first+1),float(first==0),float(y[order[:3]].sum()/t)]
    expected=[err,prob1,float(p3[y].mean())]
    low=[1/(left+num-roots),float(left==1 and num==roots),min3/t]
    high=[1/left,float(left==1),max3/t]
    for i in range(3):
        assert low[i]-1.e-12<=raw[i]<=high[i]+1.e-12
        assert low[i]-1.e-12<=expected[i]<=high[i]+1.e-12
    return pos,lo,hi,p3,dict(zip(MET+[p+m for p in ['uniform_','lower_','upper_'] for m in MET],
                              [100*x for x in raw+expected+low+high]))
def check_ties():
    # Reference enumeration on tiny synthetic ties, independent from the archive.
    from itertools import permutations,product
    for v in [np.array([2,2,2,2,2]),np.array([3,3,2,2,2]),np.array([3,2,2,2,1])]:
        seq=[list(permutations(np.flatnonzero(v==x))) for x in sorted(set(v.tolist()),reverse=True)]
        orders=np.array([sum(o,()) for o in product(*seq)])
        for count in (1,2,3):
            for targets in combinations(range(len(v)),count):
                y=np.isin(np.arange(len(v)),targets)
                ex=y[orders]
                metrics=100*np.column_stack((1/(ex.argmax(1)+1),ex[:,0],ex[:,:3].sum(1)/count))
                d=uniform_metrics(v,y,orders[0])[-1]
                for label,arr in [('uniform_',metrics.mean(0)),('lower_',metrics.min(0)),('upper_',metrics.max(0))]:
                    np.testing.assert_allclose([d[label+k] for k in MET],arr,atol=1e-12,rtol=0)

def references(x):
    # x[3,C,P]. Each reference is shared across all candidates at the same round/patch.
    return {'raw':np.zeros_like(x[:,:1]),'lse4':logsumexp(x*4,axis=1,keepdims=True)/4,
            'second':np.sort(x,axis=1)[:,-2:-1],'max':np.max(x,axis=1,keepdims=True)}
def at(a,idx):
    return np.take_along_axis(a,idx[...,None],axis=-1)[...,0]
def patch_stats(x,b,offset,start,total):
    # Earliest tied maximizer is retained for inspection. Aggregate diagnostics use all maxima.
    u=x-b
    imax=u.argmax(-1);rawmax=x.argmax(-1)
    win=u==u.max(-1,keepdims=True);original=(x==x.max(-1,keepdims=True))
    raw_at=at(x,imax);ref_at=at(np.broadcast_to(b,x.shape),imax)
    loss=x.max(-1)-raw_at
    ref_drop=at(np.broadcast_to(b,x.shape),rawmax)-ref_at
    gap=u.max(-1)-at(u,rawmax)
    np.testing.assert_allclose(ref_drop-loss,gap,atol=1.e-12,rtol=1.e-13)
    assert gap.min()>=-1.e-12
    patches=np.arange(x.shape[2])+start
    begin=8*patches-offset;end=np.minimum(8*(patches+1),total)-offset
    flags=np.stack((end<=0,(begin<0)&(end>0),begin>=0))
    assert np.all(flags.sum(0)==1)
    mass=(win[...,None,:]*flags).sum(-1)/win.sum(-1,keepdims=True)
    # For every exact winner, retain the interval of the earliest tied peak and fractions for all.
    return dict(peak=u.max(-1),ix=imax+start,begin=begin[imax],end=end[imax],raw_ix=rawmax+start,
        raw_peak=x.max(-1),raw_at=raw_at,ref_at=ref_at,pre=mass[...,0],mixed=mass[...,1],post=mass[...,2],
        count=win.sum(-1),moved=~(win&original).any(-1),reference_drop=ref_drop,raw_loss=loss,gain=gap)
def process_event(arm,e,d,z,writer,event_rows,target_rows,peak_rows,archive_truth):
    n=len(e['candidates']); t=e['stop']-e['start'];h=min(t,e['start'],256)
    assert z.shape==(1,3,n,(2*h+7)//8)
    assert int(d['anchor'])==e['start']
    assert np.array_equal(d['bounds'],[[e['start']-h,e['start']+h]])
    ix=h//8;start=max(0,ix-4);end=min(z.shape[-1],ix+8)
    x=z[0,:,:,start:end]
    assert x.shape[2]>0 and np.isfinite(x).all()
    groups=references(x)
    stats={m:patch_stats(x,b,h,start,2*h) for m,b in groups.items()}
    vals=np.stack([(stats[m]['peak']*w[:,None]).sum(0) for m in CAL for w in WEIGHTS.values()])
    canonical=ref.vectors(z,h,SPEC)
    np.testing.assert_allclose(vals,canonical,rtol=0,atol=1e-13)
    met,top,first,nt,et=ref.evaluate(canonical,e)
    # Controls against stored results when comparing the original self-contained archive.
    if archive_truth is not None:
        wide,idx,keymap=archive_truth
        for k,(m,w) in enumerate([tuple(q.split('/')) for q in RULES]):
            j=keymap[f'{arm}/4x8/{m}/max/{w}']
            np.testing.assert_array_equal(met[k],wide['scores'][idx,j])
            np.testing.assert_array_equal(top[k],wide['top'][idx,j])
    # Every classifier is computed before looking up the target vector.
    names=e['candidates'];y=np.isin(names,e['targets'])
    tie=np.argsort([hashlib.sha256(f"{e['release']}|{e['recording']}|{name}".encode()).hexdigest() for name in names])
    assert y.sum()==len(e['targets'])
    common=dict(arm=arm,source=PANELS[e['i']],event=e['event'],uid=ref.uid(e),n_targets=len(e['targets']),
                event_rows=t,pre_rows=h,patches=end-start)
    for m,st in stats.items():
        for r in range(3):
            for j,name in enumerate(names):
                peak={k:v[r,j].item() for k,v in st.items()}
                writer.writerow([arm,common['source'],e['event'],common['uid'],j,name,int(y[j]),m,r+1,
                    peak['ix'],peak['ix']-ix,peak['begin'],peak['end'],peak['raw_ix']-ix,
                    peak['raw_peak'],peak['raw_at'],peak['ref_at'],peak['peak'],peak['count'],
                    peak['pre'],peak['mixed'],peak['post'],int(peak['moved']),peak['reference_drop'],peak['raw_loss'],peak['gain']])
        for mask,label in [(y,'target'),(~y,'other')]:
            peak_rows.append({**common,'cal':m,'who':label,'n_channels':int(mask.sum()),
                **{q:float(st[q][:,mask].mean()) for q in ('pre','mixed','post','moved','reference_drop','raw_loss','gain')},
                'temporal_tie':float((st['count'][:,mask]>1).mean())})
    for k,rule in enumerate(RULES):
        m,w=rule.split('/');v=vals[k]
        order=tie[np.argsort(-v[tie],kind='stable')]
        pos,lo,hi,p3,a=uniform_metrics(v,y,order)
        np.testing.assert_array_equal(order[:3],top[k])
        np.testing.assert_allclose([a[r] for r in MET],met[k],rtol=0,atol=1e-12)
        np.testing.assert_allclose(a['uniform_Hit1'],et[k],rtol=0,atol=1e-12)
        assert pos[y].min()==first[k] and int(hi[order[0]])==nt[k]
        nr=int(y[order[:3]].sum())
        event_rows.append({**common,'rule':rule,**a,**dict(zip(['round12_'+m for m in MET],rounded_metrics(v,y,tie))),
            'first_tie':int(nt[k]>1),'third_tie':int(v[order[2]]==v[order[3]]),'n_found':nr,'reachable':min(3,int(y.sum())),
            'reached_cap':int(nr==min(3,int(y.sum()))),'targets':'|'.join(e['targets']),'first':names[order[0]],
            'top3':'|'.join(names[j] for j in order[:3]),'first_target_rank':int(first[k])})
        for j in np.flatnonzero(y):
            st=stats[m]
            target_rows.append({**common,'rule':rule,'channel':names[j],'score':v[j],'rank':int(pos[j]),
                'hit1':int(pos[j]==1),'found3':int(pos[j]<=3),'rank_lo':int(lo[j]),'rank_hi':int(hi[j]),
                'p3_uniform':float(p3[j]),'peak_disjoint_rounds':int(st['moved'][:,j].sum()),
                'event_co_targets_ahead':int(((pos<pos[j])&y).sum()),
                'peak1_offset':int(st['ix'][0,j]-ix),'peak2_offset':int(st['ix'][1,j]-ix),'peak3_offset':int(st['ix'][2,j]-ix)})

def grouped(rows,keys):
    buckets=defaultdict(list)
    for rec in rows:buckets[tuple(rec[k] for k in keys)].append(rec)
    return buckets
def macro(rows,keys):
    # Average within each source first, then across exactly three sources.
    return {k:float(np.mean([np.mean([r[k] for r in rows if r['source']==s]) for s in PANELS])) for k in keys}
def mean(rows,k):
    return float(np.mean([r[k] for r in rows]))
def middle(rows):
    return {k:mean(rows,k) for k in ['pre','mixed','post','moved','temporal_tie','reference_drop','raw_loss','gain']}
def metrics(rows):
    fields=[p+m for p in ['','uniform_','lower_','upper_','round12_'] for m in MET]
    return {**macro(rows,fields),'first_tied':sum(x['first_tie'] for x in rows),'cut_tied':sum(x['third_tie'] for x in rows),
        'targets_found':sum(x['n_found'] for x in rows),'all_reachable':sum(x['reached_cap'] for x in rows),
        'target_total':sum(x['n_targets'] for x in rows),'actual_cap':sum(x['reachable'] for x in rows),'n':len(rows)}
def summarize(rows,targets,peaks):
    s={};summary=[];pt={};ps=[];changes=[];pairs=[];channels=[]
    for (arm,rule),rs in grouped(rows,['arm','rule']).items():
        for label,part in [('all',rs),('single',[e for e in rs if e['n_targets']==1]),('multi',[e for e in rs if e['n_targets']>1])]:
            a=metrics(part)
            s[arm,rule,label]=a
            summary.append(dict(arm=arm,rule=rule,subset=label,**a))
    for (arm,cal,who),rs in grouped(peaks,['arm','cal','who']).items():
        for group,part in [('all',rs),('multi',[e for e in rs if e['n_targets']>1]),('single',[e for e in rs if e['n_targets']==1])]:
            a={k:mean(part,k) for k in ('pre','mixed','post','moved','temporal_tie','raw_loss','reference_drop','gain')}
            pt[arm,cal,who,group]=a
            ps.append(dict(arm=arm,cal=cal,who=who,subset=group,n=len(part),**a))
    for (arm,rule,src,ch),rs in grouped(targets,['arm','rule','source','channel']).items():
        channels.append(dict(arm=arm,rule=rule,source=src,channel=ch,n=len(rs),recall3_pct=100*mean(rs,'found3'),
                    hit1_pct=100*mean(rs,'hit1'),mean_rank=mean(rs,'rank'),uniform_recall3_pct=100*mean(rs,'p3_uniform')))
    emap={(r['arm'],r['rule'],r['uid']):r for r in rows}
    tmap={(r['arm'],r['rule'],r['uid'],r['channel']):r for r in targets}
    target_sets=grouped(targets,['arm','rule'])
    contrasts=[('second/avg','lse4/ema60'),('second/avg','lse4/avg'),('second/ema60','lse4/ema60'),
        ('second/avg','second/ema60'),('lse4/avg','lse4/ema60'),('lse4/ema60','raw/ema60'),
        ('second/avg','raw/avg'),('max/ema60','raw/ema60'),('max/avg','raw/avg')]
    arms=[(a,m,a,c) for a in ARMS for m,c in contrasts]
    if not args.archive:
        arms += [(a+'_noATF',r,a,r) for a in ('pair','polarity') for r in PRIMARY]
    arms += [(a,r,a.replace('polarity','pair'),r) for a in ARMS if a.startswith('polarity') for r in PRIMARY]
    for arm,r,other,ref_rule in arms:
        gaps=[]
        sample=target_sets[arm,r]
        for a in sample:
            b=tmap[other,ref_rule,a['uid'],a['channel']]
            delta=a['found3']-b['found3']
            gaps.append((a['uid'],a['n_targets']>1,delta))
            if delta:
                changes.append(dict(arm=arm,rule=r,control=other,control_rule=ref_rule,source=a['source'],event=a['event'],uid=a['uid'],
                    channel=a['channel'],n_targets=a['n_targets'],found_delta=delta,control_rank=b['rank'],rank=a['rank'],
                    control_rounds_moved=b['peak_disjoint_rounds'],rounds_moved=a['peak_disjoint_rounds']))
        for label in ('all','multi','single'):
            chosen=[(u,d) for u,ism,d in gaps if label=='all' or ism==(label=='multi')]
            a,b=s[arm,r,label],s[other,ref_rule,label]
            swaps=sum(len({d for u,d in chosen if u==eid and d})==2 for eid in set(u for u,d in chosen))
            # Stratified paired resampling. One source unit must remain a complete event.
            by_source=defaultdict(list)
            for eid in dict.fromkeys(u for u,d in chosen):
                one=emap[arm,r,eid];two=emap[other,ref_rule,eid]
                by_source[one['source']].append([one[m]-two[m] for m in MET])
            rng=np.random.default_rng(17);draws=[]
            for source_name in PANELS:
                g=np.array(by_source[source_name])
                draws.append(g[rng.integers(len(g),size=(10000,len(g)))].mean(1))
            interval=np.quantile(np.mean(draws,0),[.025,.975],axis=0)
            pairs.append(dict(arm=arm,rule=r,control=other,control_rule=ref_rule,subset=label,
                **{'delta_'+k:a[k]-b[k] for k in MET},
                **{q+k:float(interval[i,j]) for i,q in enumerate(('lo_','hi_')) for j,k in enumerate(MET)},added=sum(d==1 for u,d in chosen),lost=sum(d==-1 for u,d in chosen),
                swaps=swaps,n_targets=len(chosen),n_events=a['n']))
    for name,data in [('event_metrics.csv',rows),('target_recall.csv',targets),('channel_recall.csv',channels),
                      ('tie_sensitivity.csv',summary),('target_transitions.csv',changes),('contrasts.csv',pairs),
                      ('event_peaks.csv',peaks),('peak_summary.csv',ps)]:
        write_csv(name,data)
    by_rank=[]
    for arm in ARMS:
        for target in target_sets[arm,'second/avg']:
            cell={k:target[k] for k in ['arm','source','event','uid','channel','n_targets']}
            records={r:tmap[arm,r,target['uid'],target['channel']] for r in RULES}
            if records['lse4/ema60']['found3']==target['found3']:continue
            for r,entry in records.items():
                name=r.replace('/','_')
                cell[name]=entry['rank']
                cell[name+'_tie_size']=entry['rank_hi']-entry['rank_lo']+1
                if r.endswith('/avg'):cell[name+'_patch_offsets']='|'.join(str(entry[f'peak{i}_offset']) for i in (1,2,3))
            by_rank.append(cell)
    if by_rank:write_csv('primary_changes.csv',by_rank)
    return s,pt,pairs,by_rank

def report(s,pt,pairs,identity,by_rank):
    lines=[]
    add=lines.append
    fmt=lambda x:f"{x:.2f}"
    def trip(d,p=''):
        return ' / '.join(fmt(d[p+m]) for m in MET)
    def contrast(a,r,c,t):
        return next(row for row in pairs if (row['arm'],row['rule'],row['control'],row['control_rule'],row['subset'])==(a,r,c,t,'multi'))
    add('# MR-TRACE 19k · 起点附近的峰值与多根召回')
    add('**归档回放自检**　此页只用历史的两种保留 ATF 视图，绕过 ATF 的逐轮块分数无法从其窗口聚合值还原。' if args.archive else
        '**P0 真实观测的缓存复算**　使用四个单窗任务各 75 份缓存。所有分数均由一个输入方向的一次编码产生，列间不相加。')
    add('MSDS 服务 29 起、SWaT 35 起、WADI.A2 11 起。56 起为单根，19 起为多根。75 起包含 102 次目标标注，多根部分有 46 次。下文三项指标依次为 MRR、Hit@1、Recall@3，单位为百分数。先按事件计算，再对三个来源等权。命中目标个数直接计数。')
    add('## 1　输入条件和两项预设读出')
    add('原方向记为 pair，整体反号记为 polarity。后缀 noATF 表示绕过 ATF。每个输入向前、向后各取 h 行，h 为 256、起点行号、事件长度中的最小值。块宽 8，块号从 0 起。记 b 为 h 除 8 向下取整，范围为 [b−4, b+8)，截到实际块。只取更新后的第 1 至 3 轮。')
    add('先在同一轮和块内减去所有候选共享的参考量，再逐候选取时间最大值，最后融合三轮。lse4 的参考量为 logsumexp(4z)/4，second 取第二大值，含重复。raw 参考量为零，max 取该块通道最大值。ema60 的轮权重为 0.60、0.24、0.16，avg 为等权。下表同时改变了校正和轮权重，第 2 节拆开比较。')
    tab=['| 输入 | 读出 | 全部 75 起 ↑ | 单根 56 起 ↑ | 多根 19 起 ↑ | 多根前三找回目标 ↑ | 多根达到可行上限 ↑ |','|---|---|---|---|---|---:|---:|']
    for arm in ARMS:
        for r in PRIMARY:
            a,b,c=[s[arm,r,g] for g in ('all','single','multi')]
            tab.append(f"| {arm} | {r} | {trip(a)} | {trip(b)} | {trip(c)} | {c['targets_found']}/{c['target_total']} | {c['all_reachable']}/19 |")
    add('\n'.join(tab))
    add('WADI.A2 的 A05 标注 6 个根，前三最多覆盖一半。所有多根事件的前三理论上共能找回 43 个目标。达到可行上限指找回 min(3, 真根数) 个。多根命中数与宏 Recall@3 的分母不同，两者可能反向。')
    add('## 2　共现目标的进入、退出与互换')
    add('以下仅统计 19 起多根事件，差值为行内左项减右项，单位为百分点。进入和退出按事件内的真实目标逐个追踪，互换指同一事件同时发生进入与退出。')
    tab=['| 输入 | 读出或干预的对照 | 三指标差值 | 进入 | 退出 | 互换事件 |','|---|---|---|---:|---:|---:|']
    for arm in ARMS:
        for r,c,t in [('second/avg',arm,'lse4/ema60'),('second/ema60',arm,'lse4/ema60'),
                      ('second/avg',arm,'second/ema60'),('second/avg',arm,'raw/avg')]:
            p=contrast(arm,r,c,t)
            tab.append(f"| {arm} | {r} − {t} | {trip(p,'delta_')} | {p['added']} | {p['lost']} | {p['swaps']} |")
        if arm.endswith('_noATF'):
            for r in PRIMARY:
                p=contrast(arm,r,arm[:-6],r)
                tab.append(f"| {arm} | 绕过减保留，{r} | {trip(p,'delta_')} | {p['added']} | {p['lost']} | {p['swaps']} |")
    add('\n'.join(tab))
    a=contrast('polarity','second/avg','polarity','lse4/ema60')
    add(f"在保留 ATF 的反号窗上，简化组合使 {a['added']} 次目标进入前三，{a['lost']} 次退出，宏 Recall@3 改变 {a['delta_Recall3']:+.2f} 个百分点。单根与多根样本极不均衡，三个来源内分别只有 2、13、4 起多根事件。单个小组的变化就可能支配宏差。")
    if by_rank:
        add('### 同一目标为什么进出前三')
        add('按事件展开所有多根事件中发生前三进出的真根。先固定 EMA，比较两种校正，再固定第二名校正，比较两种轮权。不同顺序的比较可由表中四列交叉检查。偏移为相对于起点块的带符号块号，依次列第一、二、三轮，负数表示严格位于起点前。名次越小越好。')
        table=['| 输入 | 来源 · 事件 · 目标 | LSE4 EMA ↓ | LSE4 等权 ↓ | 第二名 EMA ↓ | 第二名等权 ↓ | LSE4 峰位 | 第二名峰位 |','|---|---|---:|---:|---:|---:|---|---|']
        for e in by_rank:
            if e['n_targets']<2:continue
            h=e['lse4_avg_patch_offsets'].replace('|',' / ')
            q=e['second_avg_patch_offsets'].replace('|',' / ')
            table.append(f"| {e['arm']} | {e['source']} · {e['event']} · {e['channel']} | {e['lse4_ema60']} | {e['lse4_avg']} | {e['second_ema60']} | {e['second_avg']} | {h} | {q} |")
        if len(table)>2:add('\n'.join(table))
        add('单根与多根全部进出记录见[主读出目标变化](primary_changes.csv)。[成对差值表](contrasts.csv)按来源分层重采样事件，保持事件内目标成组，种子 17，共 10,000 次，报告 2.5% 和 97.5% 分位数。小样本组区间仅作描述。')
    add('## 3　校正把峰值移到了哪里')
    add('一轮内原始峰为 p₀，校正峰为 p★，参考量为 c。候选 i 在 p★ 比沿用 p₀ 多出的相对分数，恰等于 c(p₀)−c(p★) 减去 zᵢ(p₀)−zᵢ(p★)。两块原始高低与参考变化分开存档。每次均检查此等式。共同平移保持块内名次，却可能改变跨时间最大值。峰值换块只说明读出位置变化，无法证明根因恰在该块发生。')
    add('只看标注目标。先对同一事件内的全部目标和三轮平均，再对事件等权。多块同时取到峰值时按块均分，跨界块同时包含起点前与起点后观测。若起点正好是块左边界则该块属于起点后。换块指校正与原始的全部峰位置没有交集，不能由并列选首解释。')
    tab=['| 输入 | 校正 | 纯起点前 % | 跨界 % | 纯起点后 % | 换块 % | 多根换块 % | 参考降幅 | 原分损失 | 净相对增量 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for m in CAL:
            a=pt[arm,m,'target','all'];c=pt[arm,m,'target','multi']
            tab.append(f"| {arm} | {m} | {100*a['pre']:.1f} | {100*a['mixed']:.1f} | {100*a['post']:.1f} | {100*a['moved']:.1f} | {100*c['moved']:.1f} | {a['reference_drop']:.4f} | {a['raw_loss']:.4f} | {a['gain']:.4f} |")
    add('\n'.join(tab))
    a=pt['polarity','second','target','all'];b=pt['polarity','second','other','all']
    add(f"保留 ATF 的反号窗减第二名后，真根换块率为 {100*a['moved']:.2f}%，其他候选为 {100*b['moved']:.2f}%。净相对增量是同一读出下重新选峰的收益，数值非负，不等于定位指标提升。模型能看到整个输入，早于起点的峰也可能编码事件后的信息。")
    add('## 4　同分破平是否左右排名')
    add('固定协议按分数降序，同分时由 release、recording、candidate 的 SHA-256 排序。另对每个精确并列组内的所有等可能排列计算三项期望。首个含真根的并列组有 n 人、m 个目标，真根首次出现在组内第 j 位的概率为 C(n−j,m−1)/C(n,m)。据此求 MRR 的期望。每个目标进入前三的概率等于该并列组占据的前三位置数除以组大小。')
    tab=['| 输入 | 读出 | 首位并列事件 | 第三与第四并列 | 协议排序 ↑ | 随机破平期望 ↑ |','|---|---|---:|---:|---|---|']
    for arm in ARMS:
        for r in ('raw/ema60','max/ema60',*PRIMARY):
            a=s[arm,r,'all']
            tab.append(f"| {arm} | {r} | {a['first_tied']} | {a['cut_tied']} | {trip(a)} | {trip(a,'uniform_')} |")
    add('\n'.join(tab))
    bound=max(abs(s[a,r,'all'][m]-s[a,r,'all']['round12_'+m]) for a in ARMS for r in PRIMARY for m in MET)
    add(f'只将两项预设读出的最终通道分数四舍五入至 12 位小数，所有输入条件下三项宏指标的最大变化为 {bound:.6f} 个百分点。首位并列若全为非根，Hit@1 不会变化。第三与第四并列时还要检查并列组中是否同时包含真根和非根。')
    add('减去块内最高值会让每个块的赢家归零，多个候选可能在不同块都得零。固定散列只确定评测顺序。均匀破平期望、各指标独立的最佳与最差破平界，以及最终分数四舍五入至 12 位小数后的敏感性均保存在下表，不替代基准。')
    add('## 5　复核文件')
    add('\n'.join([
    '- [逐通道三轮峰值](channel_peaks.csv) 记录块号 ix、相对块号 ix_minus_b、相对原始行半开区间、原始峰值、所选块原始值和校正参考、校正峰值及精确并列数。多峰时首个块供展示，pre、mixed、post 列对并列均分。',
    '- [逐事件与读出](event_metrics.csv) · [逐真根名次与命中](target_recall.csv) · [按通道汇总](channel_recall.csv) · [进入和退出前三的真根](target_transitions.csv)',
    '- [峰位比例逐事件](event_peaks.csv) · [峰位分组](peak_summary.csv) · [校正和轮次的受控对照](contrasts.csv) · [破平敏感性全表](tie_sensitivity.csv)',
    '- [输入与完整性核对](verification.json) · [复算脚本](../analyze.py)']))
    add('在脚本所在目录运行 python -B analyze.py 读取相邻 MRTRACE_RCA/local/cache。加 --archive 只核对历史的两条保留 ATF 路径。全部方法使用相同给定事件边界，不能将结果解释成端到端报警表现或独立泛化验证。')
    (OUT/'README.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')

def main():
    check_ties()
    events=ref.roster();calls=0
    rows=[];targets=[];peaks=[]
    wide=None
    if args.archive:
        with np.load(args.package/'results/wide/events.npz',allow_pickle=False) as f:wide=dict(f)
        mapping={k:i for i,k in enumerate(wide['keys'].tolist())}
    else:
        runtime=json.loads((CACHE/'runtime.json').read_bytes())
        assert runtime['weight'] in (ref.PUBLIC,ref.TRAINING)
    info=dict(mode='archive' if args.archive else 'p0',arms=ARMS,records_sha256=ref.sha(ref.RECORD),
        cache_runtime_sha256=None if args.archive else ref.sha(CACHE/'runtime.json'),script_sha256=ref.sha(Path(__file__)),
        checks=['Uniform tie expectations vs all permutations on small groups','Weight and recipe provenance',
            'Single-event geometry and finite closed-support logits','Independent peak formula vs official vectors',
            'Score, ranking, tied first counts and expected Hit@1 vs official evaluator','Per-channel reference drop minus logit loss identity'])
    if args.archive:info['checks'].append('Top3 and metrics vs official wide archive for every method')
    drift={}
    with (OUT/'channel_peaks.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        writer=csv.writer(fh)
        writer.writerow('arm source event uid index channel target calibration round ix ix_minus_b row_begin row_end raw_ix_minus_b raw_peak raw_at reference_at calibrated_peak n_peaks pre mixed post disjoint reference_drop raw_loss gain'.split())
        for arm in ARMS:
            count=0;drift[arm]=[]
            for k,(e,d,z) in enumerate(source(arm,events)):
                assert e['event']==events[k]['event']
                process_event(arm,e,d,z,writer,rows,targets,peaks,(wide,k,mapping) if args.archive else None)
                count+=1;calls+=len(e['candidates'])*3*len(CAL)
                if 'drift' in d:drift[arm].append(float(d['drift']))
            print(arm,'events',count,flush=True)
            assert count==75
    assert len(rows)==75*len(ARMS)*len(RULES)
    assert len(targets)==102*len(ARMS)*len(RULES)
    info.update(channel_peak_rows=calls,event_rule_rows=len(rows),target_rule_rows=len(targets),
        max_archive_drift={k:max(v,default=None) for k,v in drift.items()})
    s,pt,pairs,by_rank=summarize(rows,targets,peaks)
    report(s,pt,pairs,info,by_rank)
    (OUT/'verification.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('PASS',calls,'channel/round/calibration rows',len(targets),'target/rule rows',flush=True)

if __name__=='__main__':main()
