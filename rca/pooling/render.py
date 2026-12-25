"""Render self-contained RCA subsection. Place it in an HTML file in the parent directory."""
from evaluate import A,S,B,np,csv,BytesIO,json,ZipFile
from html import escape
from collections import Counter

def read(name):
    with (A/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def f(x):return f'{float(x)*100:.2f}'
def table(header,rows):
    return '<table><thead><tr>'+''.join(f'<th>{escape(str(x))}</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
def values(x):
    return [f(x[k]) for k in ('MRR','Hit@1','Recall@3')]

ev=read('events.csv')
me=read('mechanism_events.csv')
roster=json.loads((S/'roster.json').read_bytes())
assert [(r['source'],r['event']) for r in ev]==[(r['source'],r['event']) for r in me]
assert Counter(r['tier'] for r in ev)==dict(hit1=16,near=16,between_windows=3,within_window=25,never_top3=15)
g={k:np.mean([float(r[k]) for r in me if r[k]!='']) for k in ('chance_ever_if_miss','chance_dwell_if_miss')}
dwell=np.mean([float(r['dwell']) for r in ev if int(r['orig'])>3])
src=['MSDS-direct','SWaT','WADI.A2','macro']
met={(r['rule'],r['source']):r for r in read('metrics.csv')}
mech={(r['rule'],r['source']):r for r in read('mechanism.csv')}
factor=table(['逐 patch 通道处理','时间读出','MRR ↑','Hit@1 ↑','Recall@3 ↑'],[[ch,tm,*values(mech[rule,'macro'])] for rule,ch,tm in [('raw_lme','原 logit','整窗 LME'),('centred_lme','log-softmax','整窗 LME'),('raw_scan','原 logit','多时长扫描'),('centred_scan','log-softmax','多时长扫描')]])
names={'orig':'原生','event_scan':'通道竞争＋区间扫描','paired':'历史 paired','history_weighted':'模型与历史各半'}
comparison=table(['方法','MSDS 直接服务','SWaT','WADI.A2','三源宏平均'],[[name,*[' / '.join(values(met[rule,s])) for s in src]] for rule,name in names.items()])
labels={'orig':'原生','peak':'峰值','paired':'原配方','onset':'增量主比较','post':'仅后段','onset_diff':'原值与差分变化','change_only':'仅变化','balanced':'三类均衡','agreement':'取中位数','sym_stat':'短窗与历史','event_vote':'逐点评秩','event_scan':'通道竞争＋区间扫描','scan_paired':'扫描替换原生','peak_paired':'峰值替换原生','reliability':'相关性降权','early_paired':'后段替换原生','history_weighted':'模型与历史各半'}
alltable=table(['规则','计算要点','MRR ↑','Hit@1 ↑','Recall@3 ↑'],[[k,name,*values(met[k,'macro'])] for k,name in labels.items()])

def svg():
    # Plot only measured samples. Horizontal position is ordinal within a window.
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 298" width="100%" role="img" aria-label="SWaT 两个事件中 LIT301 与最强非目标的原始 patch logit 对比">','<rect width="1020" height="298" rx="6" fill="#f7f9fa"/>']
    def text(x,y,s,col='#173443',anchor='start',size=14):
        lines.append(f'<text x="{x}" y="{y}" fill="{col}" font-family="system-ui,sans-serif" text-anchor="{anchor}" font-size="{size}">{s}</text>')
    with ZipFile(B) as z:
        for col,(event,category) in enumerate([('A32','目标仅短暂领先'),('A07','目标维持较强证据')]):
            e=next(x for x in ev if x['source']=='SWaT' and x['event']==event)
            j=int(e['index'])
            cols=roster[1][j]['candidates']
            a=cols.index(e['representative'])
            n=cols.index(e['rival'])
            with np.load(BytesIO(z.read(f'blocks/base-1-{j:02d}.npz'))) as d:
                s=d['block'].astype(float)[0]
            x0=col*505+56
            text(x0,25,f'SWaT {event} · {category}',size=16)
            text(x0,48,'目标 LIT301','#006c74')
            text(x0+130,48,'最强非目标 '+e['rival'],'#ac5622')
            vals=s[[n,a]]
            low=int(np.floor(vals.min()))
            high=int(np.ceil(vals.max()))
            xx=lambda p:x0+420*p/(s.shape[1]-1)
            yy=lambda v:66+148*(high-v)/(high-low)
            for q in (low,(low+high)/2,high):
                y=yy(q)
                text(x0-9,y+4,str(q),anchor='end')
                lines.append(f'<path d="M{x0} {y}h420" stroke="#c7d1d6" stroke-dasharray="4 3" fill="none"/>')
            for series,ink in zip(vals,['#ac5622','#006c74']):
                points=' '.join(f'{xx(p):.2f},{yy(v):.2f}' for p,v in enumerate(series))
                lines.append(f'<polyline points="{points}" fill="none" stroke="{ink}" stroke-width="2.5" stroke-linejoin="round"/>')
            text(x0,237,'1')
            text(x0+420,237,str(s.shape[1]),anchor='end')
            text(x0+210,237,'首窗 patch 序号',anchor='middle')
            text(x0,274,f"事件名次　峰值第 {e['peak']}　原生第 {e['orig']}　扫描第 {e['event_scan']}",size=15)
    return ''.join(lines+['</svg>'])

fragment=f"""<section id="frozen-pooling">
<h2>固定骨干后，时间读出能挽回多少根因排名？</h2>
<p>在相同事件输入下，按多个时长搜索通道相对证据，宏 MRR 从 <strong>35.49 提高到 38.89</strong>，三个来源都上升。加入事件前历史，模型与变化统计各占一半时达到 <strong>55.81</strong>，但比旧配方高出的部分主要来自 11 个 WADI 事件。两种读出对历史信息的要求不同。</p>
<p>每格依次为 <strong>MRR ↑ / Hit@1 ↑ / Recall@3 ↑</strong>，单位均为百分数。先在来源内按事件平均，再对三个来源等权。MSDS 只含 29 次服务直接注入，SWaT 35 次，WADI.A2 11 次。所有事件均已给定起止，以下实验不改变 19k 权重或末轮二维分数。</p>
{comparison}
<h3>时间维与通道维各自起了什么作用</h3>
{factor}
<p>每窗保留通道 × patch 的 logit 矩阵。先在每个 patch 沿通道做 log-softmax，消除所有通道同时升高的共同项。再对每个通道枚举窗内连续区间，长度取 1、2、4、… 及完整窗口的 patch 数，去重。每种长度取所有窗口、所有起点中最大的区间均值，将其跨通道降序中秩 r 转为 −ln((r−0.5)/C)，C 为候选数。最后等权平均各长度的秩证据。整个过程只读现有模型分数，区间和可由前缀和计算。</p>
<p>区间扫描配合通道竞争，相对原生有 22 起事件首个真根因前移、8 起后移、45 起不变。宏 MRR 差值为 +3.41 个百分点，分层配对重采样区间为 [+0.84, +6.21]。单独做通道竞争时 MRR 几乎不变，却使 Recall@3 提高 4.38 个百分点。单改时间扫描时 Hit@1 上升，Recall@3 下降。两因素交互对 MRR 的估计为 +1.55 个百分点，区间 [−2.21, +5.86]，尚不能确定存在协同作用。</p>
<h3>峰值和整窗平均都有可能排错</h3>
<figure style="margin:1em 0">{svg()}<figcaption>纵轴是未激活的根因 logit，横轴是首窗内的 patch 序号。两图纵轴范围独立。排名使用整个事件的全部窗口，A32 有两个窗口，A07 只有一个。</figcaption></figure>
<p>SWaT A32 中，LIT301 的全局峰值比 AIT201 高 1.77。取所有窗口中最大的时间对数均指数（LME）后，两者相对各自峰值的损失分别为 3.27 和 0.89，LIT301 反而落后 0.62。A07 中同一目标维持强证据，整窗 LME 排第 1，改取峰值跌至第 8。全体事件中，峰值挽回 4 次首位，同时损失 2 次。</p>
<h3>43 个未进前三的事件中，谁有望靠重新聚合挽回</h3>
<ul>
<li><strong>跨窗口丢失 3 起。</strong>至少一窗聚合后进过前三。WADI.A2 A01 的 1_MV_001_STATUS 首窗第 1，后八窗最好的名次也只有第 20。每个通道单独取跨窗最大值后，该目标跌至第 25。区间扫描回到第 10，仍未找回首位。建议在训练中显式区分初始变化与后续传播。</li>
<li><strong>仅在个别 patch 进过前三 25 起。</strong>区间扫描只使其中 1 起重回前三。SWaT A28 共 265 窗，P302 虽有一次或多次排名第一，进入前三的物理时间加权占比仅 0.03%。偶发高峰不能直接当作可恢复的稳定证据。</li>
<li><strong>所有 patch 都没进过前三 15 起。</strong>其中 MSDS image-iteration-1000 仅 5 点，只有 1 个 patch，glance 排第 6。全部 75 起中有 12 起只有一个 patch，时间聚合在这些事件上无法产生稀释。优先检查短窗编码及跨通道竞争。</li>
</ul>
<p>对这 43 起事件，65.12% 曾在某个 patch 命中前三。固定所有分数，在原生前三之外随机抽取等量目标，期望也有 {f(g['chance_ever_if_miss'])}% 命中。按物理时间给重叠窗口均分权重后，实际前三驻留比例为 {f(dwell)}%，随机参照为 {f(g['chance_dwell_if_miss'])}%。两组比例都只表示至少一个目标出现，不能替代多目标 Recall@3。</p>
<h3>加入历史时，哪些提升值得保留</h3>
<p>旧配方 paired 对事件内原生读出、对称短窗读出、历史变化稀有度各投一票。新对照将两个模型视图各给 1/4，另 1/2 给历史稀有度。后者比较起点两侧相邻等长均值差与过去 512 点中同长度变化，长度按 2 的幂递增，最多取事件开始后 256 点。该方法需要可用历史和已知起点。</p>
<p>相对 paired，模型与历史各半的宏 MRR 高 4.15 个百分点，区间 [−1.86, +10.87]。逐事件首个真根因前移 18 次、后移 17 次。去掉 WADI 后，剩下两源的宏 MRR 反降 2.49 个百分点。预先指定的主比较额外加入起点前后的 logit 变化，宏 MRR 降至 49.66，Recall@3 升至 59.31。不能据此为所有场景默认提高历史权重。</p>
<p><strong>架构优先项。</strong>在 19 个多目标事件中，paired 对首个真因的 Hit@1 为 31.58%，对全部目标的 Recall@3 仅 22.81%。模型与历史各半时为 36.84% 和 28.07%。下一版可保留独立逐通道的多标签输出，在其旁加入短脉冲和持续区间两类证据，单独监督每个真实目标的覆盖。使用合成的已知注入时间测试起点偏移、部分历史缺失及多源并发，再冻结读出到新记录验证。这些设计仍待训练验证。</p>
<details><summary>查看全部固定规则、复算脚本及逐事件结果</summary>
{alltable}
<p>以上为已见基准的探索。主比较和其余新规则先固定再统一运行，2×2 分解为后续机制诊断。区间采用 10,000 次来源内事件配对重采样的第 2.5 和 97.5 百分位。每来源仅一条记录，事件相关性可能使区间偏窄。没有按来源或单个事件挑选推理规则。</p>
<p><a href="pooling/README.md">复算与公式</a> · <a href="pooling/rules.py">固定规则</a> · <a href="pooling/evaluate.py">评测</a> · <a href="pooling/metrics.csv">各来源得分</a> · <a href="pooling/events.csv">75 起事件</a> · <a href="pooling/channel_ranks.csv">逐通道名次</a> · <a href="pooling/paired_deltas.csv">配对区间</a> · <a href="pooling/mechanism_deltas.csv">机制对照</a></p>
</details>
</section>"""
(A/'fragment.html').write_text(fragment,encoding='utf-8')
