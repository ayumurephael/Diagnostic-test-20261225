from collections import defaultdict
import json,csv
import numpy as np
from pathlib import Path
from layout import INPUT as R
def report(table,fmt,records):
    saved=defaultdict(list)
    with open(R/'historical.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):saved[r['panel']].append([float(r[k]) for k in ('MRR_pct','Hit@1_pct','Recall@3_pct')])
    assert all(len(v)==16 for v in saved.values())
    results=[]
    for i,ds in enumerate(['MSDS 服务','SWaT','WADI.A2','MSDS 代理']):
        obs=np.nanmax(saved[ds],0)
        current=np.mean([r['scores']['four_native'] for r in records if r['i']==i],0)
        results.append([ds,fmt(obs/100),fmt(current),' / '.join(f'{v:+.2f}' for v in current*100-obs)])
    proxy=records[75:]
    comp=[]
    for k,label in [('native','原生'),('noATF','绕过 ATF'),('placebo','仅参考负对照'),('four_native','四路等权')]:
        groups=defaultdict(list)
        for r in proxy:groups[tuple(sorted(r['targets']))].append(r['scores'][k])
        comp.append([label,fmt(np.mean([r['scores'][k] for r in proxy],0)),fmt(np.mean([np.mean(x,0) for x in groups.values()],0))])
    return ('<h3>距离同项目的强基线还有多远</h3><p>按<a href="results/historical.csv">既有项目存档的 16 种外部方法</a>分别取每列已报告的最高分，顺序仍为 MRR / Hit@1 / Recall@3。不同列可能来自不同方法。这里包含 PatchTST 的 RCA 适配。仅作历史参照，未重新训练基线或统一其参考数据权限。</p>'+
        table(['面板','历史分列最高 ↑','统一三轮四路 ↑','差值（百分点）'],results)+
        '<p>服务定位的 Recall@3 已超过旧表中 RCD 的 89.66，但首位命中仍落后 KernelSHAP。SWaT 的三项最高均来自 PatchTST 适配。WADI 的分数超过旧表最高，样本只有 11 起，单次首位命中就能影响 9.09 个百分点。MSDS 指标代理仍远低于 GDN。</p>',
        '<h3>重复目标会不会高估性能</h3><p>把目标集合相同的事件分到一组，先组内平均，再对 17 个不同集合等权。仅作事后诊断，不能代替事件级主协议。这种统计能检验 495 次相同单目标事件的影响；极小组依然有很大方差。</p>'+
        table(['指标代理','577 事件等权 ↑','17 个目标集合等权 ↑'],comp))
