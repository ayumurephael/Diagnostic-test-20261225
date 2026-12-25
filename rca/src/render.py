from pathlib import Path
import json,re,html
import numpy as np
from layout import ROOT, RESULTS, REPORT
def resolve(f):
    if f.startswith("pooling/"):
        return ROOT/f
    if f.endswith(".json"):
        return RESULTS/f
    return ROOT/"templates"/f
def read(f):return resolve(f).read_text(encoding='utf8')
def load(f):return json.loads(read(f+'.json'))
S=load('summary');M=S['core'];P=S['proxy'];U=load('stress');T=U['core'];V=U['proxy']
records=load('full_events');cases=records[:75];proxy=records[75:];ctrl=load('mechanisms')
names=['MSDS 服务','SWaT','WADI.A2']
def fmt(x):return ' / '.join(f'{100*v:.2f}' for v in x)
def table(head,rows,highlight=()):
    tr=lambda row,tag:' '.join('<'+tag+'>'+str(v)+'</'+tag+'>' for v in row)
    return '<div class="scroll"><table><thead><tr>'+tr(head,'th')+'</tr></thead><tbody>'+''.join('<tr'+(' class="accent"' if i in highlight else '')+'>'+tr(row,'td')+'</tr>' for i,row in enumerate(rows))+'</tbody></table></div>'
def overview(rows,highlight=()):
    out=[]
    for k,t in rows:
        m=M[k] if k in M else T[k]
        out.append([t]+[fmt(g) for g in m['group']]+[fmt(m['macro'])])
    return table(['统一规则',*names,'三来源等权 ↑'],out,highlight)
def detail(rows,highlight=(),scope=M):
    lines=[]
    for k,t in rows:
        u=scope[k];a,b=u['ci']
        lines.append([t,*[f'{x*100:.2f}' for x in u['macro']],f"{u['wins']} / {u['loss']}",f"[{a*100:+.2f}, {b*100:+.2f}]"])
    return table(['干预或读出','MRR ↑','Hit@1 ↑','Recall@3 ↑','前移 / 后移','ΔMRR 95% 区间'],lines,highlight)
def bar(rows):
    return '<div>'+''.join(f'<div class="bar"><span>{label}</span><i style="width:{100*x:.2f}%"></i><em>{x*100:.2f}</em></div>' for label,x in rows)+'</div>'
def pct(x):return f'{100*x:.2f}'
def final(head,body):return f'<section id="{head}">{body}</section>'
def comp(a,b):
    rng=np.random.default_rng(17)
    delta=[np.array([r["scores"][b][0]-r["scores"][a][0] for r in cases if r['i']==i]) for i in range(3)]
    pts=np.mean([rng.choice(x,(10000,len(x))).mean(1) for x in delta],0)
    lo,hi=np.percentile(pts*100,[2.5,97.5])
    return f'{np.mean([x.mean() for x in delta])*100:+.2f} [{lo:+.2f}, {hi:+.2f}]'
def mrr(sub,key):return pct(np.mean([r['scores'][key][0] for r in sub]))
def macro(sub,key):return fmt(np.mean([r['scores'][key] for r in sub],axis=0))
def support():
    lines=[]
    for i,name in enumerate(names+['MSDS 指标代理']):
        g=[r for r in records if r['i']==i]
        g1=[r for r in g if r['patches']==1];g2=[r for r in g if r['patches']>1]
        lines.append([name,f'{len(g1)}/{len(g)}',mrr(g1,'native') if g1 else '—',mrr(g2,'native'),mrr(g,'r1'),mrr(g,'native')])
    return table(['来源','单块数','单块 MRR ↑','多块 MRR ↑','一轮 MRR ↑','三轮 MRR ↑'],lines)
def gates():
    rows=[]
    for i,name in enumerate(names):
        t=[c for c in ctrl if c['i']==i and c['view']=='pair']
        avg=lambda k:np.mean([c[k] for c in t],axis=0)
        g=avg('gate');n,c,l=avg('router').mean((0,1))
        rows.append([name,fmt(g[8:11]),fmt(g[11:14]),f'{n:.3f}',f'{c:.2f}',f'{l:.3f}', ' / '.join(f'{a:.3f}' for a in avg('cos'))])
    return table(['对称窗','时间流 1/8/32× (%)','关系流 1/8/32× (%)','空质量','正权供体数','MM 变化 L1','相邻轮上下文余弦'],rows)
def proxy_table():
    rows=[]
    for k,name in [('native','原生'),('r1','一轮'),('scan1','一轮扫描'),('pair','对称窗'),('four_native','四路等权'),('rarity','仅历史位移'),('noATF','两侧均用融合前细尺度'),('fineQ','仅接收侧用细尺度'),('fineKV','仅证据侧用细尺度'),('noRelation','屏蔽关系流')]:
        rows.append([name]+[fmt(P[k]['macro'])]+[mrr([r for r in proxy if lo<=r['n']<hi],k) for lo,hi in [(1,2),(2,9),(9,10**9)]])
    return table(['MSDS 指标代理','MRR / Hit@1 / R@3 ↑','1 点 MRR ↑','2–8 点 MRR ↑','9 点以上 MRR ↑'],rows,(6,7))
def strength():
    a=np.array([e['norm'] for e in cases]).mean(0)
    s=np.median([q['std'] for q in cases],0)
    return table(['更新轮次','消息 / 状态','GRU / 状态','FFN / 状态','总增量 / 状态','通道 logit 标准差'],[[f'R{i+1}',*[f'{v:.3f}' for v in row],f'{s[i+1]:.3f}'] for i,row in enumerate(a)])
def stress():
    return table(['输入','三直接源 MRR / Hit@1 / R@3 ↑','指标代理 MRR / Hit@1 / R@3 ↑'],[[label,fmt(T[k]['macro']),fmt(V[k]['macro'])] for k,label in [('native','完整原生'),('truncated','只看事件前 min(256,L) 点'),('placebo','仅参考伪窗的中位 logit'),('centered','前段减参考中位数'),('pval','前段在参考中的经验尾部'),('calibrated','以去背景票替代边界票'),('pair','对称窗口'),('floor','至少保留两个 patch 长前文'),('floorFour','四路中的前文设下限'),('fineFour','四路中用融合前细尺度代替扫描')]])
def shift():
    rows=[]
    for key,caption in [('earlier','提早'),('later','推迟')]:
        u=U[key]
        count=sum(key+'_four' in r['scores'] for r in cases)
        for code,suffix,txt in [('native','base','原生'),('scan3','scan','三轮扫描'),('four_native','four','四路')]:
            rows.append([caption,txt,count,fmt(u[code]['macro']),fmt(u[key+'_'+suffix]['macro'])])
    return table(['边界','方法','同批事件数','准确边界 MRR / Hit@1 / R@3 ↑','平移后 MRR / Hit@1 / R@3 ↑'],rows)
def page():
    from comparison import report
    history_table,proxy_balance=report(table,fmt,records)
    intro=f"""
<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MR-TRACE 19k · 根因定位诊断与冻结读出</title><style>{read('theme.css')}</style></head><body><main>
<header><div class="tag">MR-TRACE　/　19,000 STEPS　/　RCA　·　2026.12.19</div>
<h1>第一轮已经找到的根因，为什么在第三轮掉队？</h1>
<p>75 起直接目标事件与 577 起指标代理事件。冻结同一份权重，分开检查输入、跨尺度融合、跨通道路由、迭代更新和时间读出。每个百分数都可以回到事件和候选核验。</p></header>
<nav><a href="#result">结果</a><a href="#depth">迭代</a><a href="#attention">通道竞争</a><a href="#encoder">骨干</a><a href="#cases">逐事件</a><a href="#frozen-pooling">时间读出</a><a href="#views">历史与压力测试</a><a href="#proxy">指标代理</a><a href="#next">架构建议</a><a href="#repro">复核</a></nav>
<div class="cards"><div>原生三轮 · 三源 MRR ↑<span>35.49%</span>420 个模型窗口</div><div>同输入 · 一轮扫描<span>40.99%</span>29 起前移，12 起后移</div><div>允许历史 · 四路等权<span>59.38%</span>27 / 75 起直接命中第一</div></div>
<section id="result"><h2>三项结论决定下一步怎么改</h2>
<ol><li><b>先保留第一轮结果，再决定是否细化。</b>第一轮与第三轮共用末端读出头。第一轮宏 MRR 高 2.51 个百分点，单独比较的不确定区间跨零。加上区间扫描后，相对原生的三项指标在三个来源上都升高。后续两轮也能挽救部分事件。</li>
<li><b>事发前后变化比固定加长窗口更有用。</b>让模型并看事件与对称边界，再加入原值变化和一阶差分变化的历史稀有度，三个来源 MRR 都超过原生。相对上次三路 51.66%，宏 MRR 再升 7.72 个百分点，其中 WADI 贡献最大。</li>
<li><b>接收侧的跨尺度融合需要独立控制。</b>对 577 个代理事件，仅接收侧改用细尺度就把 MRR 从 25.60 提至 41.69。服务定位的变化方向相反。固定删掉整个关系流或跨尺度模块风险很大。</li></ol>
<p><b>每格依次是 MRR ↑ / Hit@1 ↑ / Recall@3 ↑，单位 %。</b>先在每个来源内等权平均事件，再等权平均三个来源。直接目标为 29 起服务注入、35 起 SWaT 攻击、11 起 WADI.A2 攻击。另有 577 起指标级代理，单列。</p>
{overview([('native','原生三轮'),('r1','第一轮 · 原池化'),('scan3','第三轮 · 区间扫描'),('scan1','第一轮 · 区间扫描'),('pair','仅边界对称窗'),('paired','旧三路参考'),('dualStat','仅两项历史统计'),('four_r1','一轮四路'),('four_native','三轮四路'),('four_noRelation','仅边界窗屏蔽关系流'),('four_noATF','仅边界窗绕过 ATF')],(3,8))}
<aside>保留三轮四路作为历史可用时的主候选。探索性消融中，屏蔽边界窗关系流达到 60.49 / 44.73 / 64.56，相对完整四路 ΔMRR 为 {comp('four_native','four_noRelation')} 个百分点，尚不足以选择永久删层。完整四路相对旧三路为 {comp('paired','four_native')} 个百分点。</aside>
<p>在相同的事件输入下，一轮扫描的增幅为 +5.50 / +4.20 / +9.41 个百分点。引入额外前文后，四路相对原生提高 +23.90 / +21.46 / +32.13 个百分点。原生至四路有 23 起从前三之外进入前三，2 起反向退出。75 起按事件等权的四路结果为 {macro(cases,'four_native')}。去掉 WADI 后，MSDS 服务与 SWaT 等权的宏 MRR 为 {pct(np.mean([g[0] for g in M['four_native']['group'][:2]]))}，原生为 {pct(np.mean([g[0] for g in M['native']['group'][:2]]))}。</p>
{history_table}<aside class="caution">这些结果以已知事件边界为前提。19k 已据历史成绩选过，方法也用同一基准做过探索。统一公式不读取目标、文件名或来源，仍需独立验证。高于部分历史条目的同口径数字不等于新的 SOTA。下文的置信区间为按来源分层、同事件配对的 10,000 次重采样，种子 17。每个来源只有一条长记录，事件相关性和多重比较均可能使区间过乐观。</aside></section>
"""
    depth=f"""
<section id="depth"><h2>一 · 把迭代深度和时间读出正交拆开</h2>
<p>初态 H 是八层双流编码和 ATF 融合后的细尺度特征。ACER 在每轮更新查询、接收门、GRU 记忆与 FFN；系统证据的 K/V 只生成一次。GRU 沿网络深度迭代，在不同窗口之间不传递记忆。每轮都用同一个 LayerNorm 与线性头投影为通道 × patch 矩阵。原训练只在第三轮的池化输出上施加通道 BCE。</p>
{detail([('r0','更新前投影'),('r1','第一轮'),('r2','第二轮'),('native','第三轮'),('roundAvg','三轮原生秩平均'),('scan1','第一轮扫描'),('scan2','第二轮扫描'),('scan3','第三轮扫描'),('roundScan','三轮扫描平均')],(3,5))}
<p class="tiny">前移 / 后移与 ΔMRR 均对原生，单位为事件数、百分点。第一轮相对第三轮单独比较的区间为 [−0.66, +5.72]。记录的头是同一个末轮头，未在前两轮重新拟合。R0 是投影探针，分数低不能推出 H 没有根因信息。</p>
{bar([('更新前',M['r0']['macro'][0]),('第一轮',M['r1']['macro'][0]),('第二轮',M['r2']['macro'][0]),('第三轮',M['native']['macro'][0]),('第一轮扫描',M['scan1']['macro'][0]),('历史四路',M['four_native']['macro'][0])])}
<p class="tiny">三源宏 MRR ↑ (%)，条长对应 0 至 100。</p>
<p>第一轮到第三轮，18 起预测第一名改变，17 起真实目标前移，25 起后移。新增第一名命中 1 起，丢失 4 起。第二轮到第三轮新增 0 起，丢失 2 起。<b>SWaT A36</b> 的目标对最强错误候选的整事件 logit 差从 +0.013 变为 −0.286，名次从 1 降为 4。<b>A07</b> 则从 −0.136 变为 +0.045，名次从 4 升为 1。两例均可在下方逐轮查看。</p>
{strength()}
<p>以每个事件全部窗口、候选、patch 的向量二范数之和作分母，先求该轮分量相对输入状态的比值，再平均 75 个事件。第一轮残差重写幅度最大。最后一列是各候选跨窗最大 logit 的通道标准差在事件上的中位数。分数收缩只有在相对顺序变化时才影响排名。</p>
<h3>更新中的哪一部分有用</h3>
{detail([('native','三轮原生'),('noCarry','每轮清空 GRU 上轮记忆'),('noGRU','移除 GRU 注入，保留 FFN'),('noFF','移除接收 FFN'),('noMessage','ACER 上下文置零'),('fixedRead','重复第一轮上下文'),('noLag','相对时间偏置清零'),('reverseKV','系统 K/V 时间翻转'),('uniform','证据值均匀平均'),('noCompetition','去通道竞争，直接时间注意力')])}
<p>去掉全部 ACER 消息或接收 FFN 的损失大于只去掉跨轮记忆。单独清空记忆仍保留上轮残差状态，不能视作完全截断。翻转 K/V 只有 2 起改变首选，去时滞偏置仅 5 起改变首个正确目标名次。时间顺序仍通过主干、位置编码和 patch 内点序存在，翻转对照只检验解码时 K/V 与槽位的对应。若时滞偏置为零且掩码一致，成对置换 K/V 在数学上就不改变注意力结果。</p></section>
"""

    arch=f"""
<section id="attention"><h2>二 · ACER 先分给通道的证据，有多少被第二次归一化抵消？</h2>
<p>对一个注意力头，i 为接收通道，p 为目标 patch，v 为证据 patch。只考虑有效位置。</p>
<div class="math">sᵢₚᵥ = qᵢₚ · kᵥ / √d　　βᵢₚᵥ = softmaxᵢ(sᵢₚᵥ)<br>αᵢₚᵥ = βᵢₚᵥ exp(bₚ₋ᵥ) / Σᵤ βᵢₚᵤ exp(bₚ₋ᵤ)　　cᵢₚ = Σᵥ αᵢₚᵥ Vᵥ</div>
<p>若某接收者的 β 时间曲线整体放大同一正常数，分子和分母同比缩放，α 不变。若只有一个有效证据块，所有有效接收者均得到同一 V，该路径对 Q、K 和时间偏置的导数为零。多轮重算查询也不能恢复竞争强度。个体特征仍可经接收门、残差和 FFN 影响输出。</p>
{support()}
<p>在上述 508 起单块事件上，去竞争、去时滞、重复第一次读取、翻转证据或直接平均 V 相对原生的最大绝对 logit 差都为 0。<a href="sync/support.json">单块梯度探针</a>独立验证了读出路径。服务级短窗反而优于长窗，故单块退化是可证明的结构限制，不能独自解释错误率。</p>
<h3>直接保留绝对强度有没有用</h3>
<p>令 mᵢₚ 为有效通道数乘 β 在有效证据时间上的均值。冻结参数，将每头上下文乘 2m/(1+m)。均匀竞争时系数为 1，并且不超过 2。另测仅拿 m 在各头、时间及轮次的均值排序。前段窗只取事件前 min(256,L) 个点；对称窗额外向前取同样长的历史。</p>
{overview([('after','事件前段窗'),('after_mass','前段 · 竞争强度调制'),('after_beta','前段 · 仅竞争强度'),('pair','对称窗'),('pair_mass','对称 · 竞争强度调制'),('pair_beta','对称 · 仅竞争强度')])}
<p>直接放大注入向量把前段 MRR 拉低 8.13 个百分点。对称窗在 WADI 有改善，在另外两组有损失。建议将归一化前的强度作为可学习的信息单独送入接收门，并保留零初始化回退，避免冻结推理时强改隐状态尺度。</p></section>
<section id="encoder"><h2>三 · 跨尺度特征、关系流与路由的责任分解</h2>
<p>保留原时间切窗与标准化。ATF 将内部 1、8、32 倍的时间流和关系流分别融合。其输出分成两路，一路是每个候选的接收初态 H，另一路经点级跨通道 PMA 汇总、按时间重新压成共享证据 E。下表的“仅接收”替换整个初态及其残差，影响超过单个查询投影。</p>
{overview([('native','完整模型'),('noATF','两侧改为融合前细尺度'),('fineQ','仅接收初态改为细尺度'),('fineKV','仅共享证据改为细尺度'),('noTemporal','融合后屏蔽时间流'),('noRelation','融合后屏蔽关系流'),('noRouting','从首层屏蔽所有路由输出'),('noStats','八项统计量全部置零'),('pair','对称窗 · 完整模型'),('pair_noATF','对称窗 · 绕过 ATF'),('pair_noRelation','对称窗 · 屏蔽关系流')])}
<p>屏蔽关系流与逐层屏蔽跨通道注意力的三源指标相同。模型从全零关系状态出发，关系分支的 FFN 不含偏置，时间流不接收关系流回写。关路由时 ATF 的独立投影也不会把零关系流重新变为非零。两个干预高度相关，不重复计为两条独立证据。关系流在服务定位有帮助，却可能妨碍直接受攻击传感器的辨认。</p>
<p>八项统计为均值、标准差、最小、最大、平均绝对一阶差、平均绝对二阶差、中位数及四分位距，来自原分辨率支持区间。置零后每组 MRR 均下降。下一版应保留统计路径，并补充跨边界变化，避免仅对事发后的静态片段做对比。</p>
{gates()}
<p class="tiny">对称窗，按事件平均。门值为第二阶段最终目标 1× 上的三项权重，8× 已受第一阶段影响，不能直接解释为独立贡献。供体数、空质量和 MM 变化量先在内部尺度、层、头、槽和接收者上等权汇总。余弦为各事件整窗每轮信息读取向量展平后的第 1→2 与第 2→3 轮。</p>
<p><b>关系传递的两个风险。</b>在 123 个候选的 WADI 上，一个接收者的每头每槽平均仍有 64.01 个正权供体，且后两轮读取向量余弦达到 0.966。正权数量不等于有效供体数，相似也不证明没有增量。固定第一次读取令对称窗宏 MRR 从 43.36 降至 39.51，动态查询仍有作用。</p>
<p>骨干的 MM 三次优化与解码端三轮 GRU 是不同操作。将 MM 输出改为第一次投影、补回未分配质量，保持 GRU 三轮。对称窗宏 MRR 为 {pct(M['pair_mm1']['macro'][0])}，前段为 {pct(M['after_mm1']['macro'][0])}。没有充分证据把减少 MM 当作主要收益来源。检查点的 128 个路由阈值均为负，独立高斯输入也有稠密支持，详见<a href="sync/audit.md">架构审计</a>和<a href="sync/noise.json">独立噪声对照</a>。</p>
<h3>输入完全同形时，谁是源头可能不可辨认</h3>
<p>按标准化、裁剪至 ±30 后的整段输入与观测掩码逐列比较。75 起中有 10 起至少一个真根因与错误候选完全同形，换成对称窗仍有 11 起出现同形。时间戳共享且网络对通道置换等变，理想精度下同形接收者缺少可用区分信息。并列散列能确定输出顺序，却不增加可识别性。</p>
<p>SWaT A14 的 MV303 在事件内为常数，且与非目标同形，原生排 47，四路仍排 45。A11 的 FIT401 有 97.50% 采样点触及裁剪区，原生排 48，对称窗排 1，四路却落到 12。WADI A06 的两个目标均为常数且存在同形干扰，四路首个目标只排 55。这里要同时检查测量饱和、观测代理、控制动作和维护记录，单凭标签不能认定故障原因。</p></section>
"""
    explorer=read('explorer.html').replace('__DATA__',read('atlas.json').replace('</','<\\/'))
    pool=re.sub(r'<table>(.*?)</table>',r'<div class="scroll"><table>\1</table></div>',read('pooling/fragment.html'),flags=re.S)
    views=f"""
<section id="views"><h2>四 · 把事发前的变化与事件内证据放在同一排名中</h2>
<p>训练父窗主要覆盖 256 到 8,192 点；直接评测的事件最短 4 点。训练通常利用父序列前 64 个时刻估计统计量。评测优先使用归档参考，没有独立参考时以事发前最多 512 行回退。二者都使用中位数和 IQR，IQR 低于 0.001 时缩放置 1。真正在推理时送入网络的观察范围也有差别。</p>
<ol>
<li><b>事件扫描票 A。</b>对给定 [a,b) 内的窗口 W=512、步长 128，最后一个窗口右对齐。每个 patch 沿通道 log-softmax。每种 2 的幂长度以及完整长度，枚举连续区间，对各通道取区间平均值在所有窗口和起点上的最大值，转换为秩证据后等权平均。投票前再对最终扫描分数做一次跨通道秩变换。</li>
<li><b>边界票 B。</b>h=min(256,b−a,可用前文长度)。把 [a−h,a+h) 作为连续窗口，用与事件相同的标准化，保留原始读出。相等长度保持起点处在窗中央，起点可以落在同一 patch 内。探索性消融仅将此窗 ATF 后的关系半部置零，接收侧和共享证据侧同步重算。其余三票不变。</li>
<li><b>原值票 C、差分票 D。</b>分别对未经模型裁剪的原序列及其一阶差分计算，第一行差分补零，后续跨起点差分不截断。取事发前 n≤512 行，后段至多 256 行。在 k=1,2,4,…≤min(⌊n/2⌋,b−a,256) 上，计算起点前后各 k 点的均值差绝对值 δ。把历史中的相邻两段 k 点沿时间逐行滑动，得有效对集合 H。仅保留两段都没有缺失的比较。</li></ol>
<div class="math">pᵢₖ = (1 + #&#123;d ∈ Hᵢₖ ｜ d ≥ δᵢₖ − εᵢ&#125;) / (1 + |Hᵢₖ|)　　Rᵢ = meanₖ[−log pᵢₖ]<br>秩证据 E(xᵢ) = −log((rank↓(xᵢ) − 0.5) / N)　　Sᵢ = [E(Aᵢ) + E(Bᵢ) + E(Cᵢ) + E(Dᵢ)] / 4</div>
<p>εᵢ 为 10⁻⁸ 乘该路前后段的最大绝对值与 1 的较大者，界面处缺失的尺度贡献 0。秩相同取中秩。经验尾部用于描述罕见程度，滑窗重叠，不解释为独立检验的 p 值。四票均不读取真实目标。最终同分用原协议的版本、记录、候选拼接后 SHA-256 升序。分数用于排序，不是校准概率。</p>
{detail([('paired','旧三路'),('combined','A、B 各 1/4，C 占 1/2'),('combined_flux','D 换绝对差分变化'),('combined_resid','D 换条件残差变化'),('combined_energy','D 换条件差分幅度变化'),('rawFour_native','A 换原生 LME'),('four_r1','四路 · 一轮'),('four_r2','四路 · 二轮'),('four_native','四路 · 三轮'),('four_noRelation','四路 · 边界关关系流'),('four_noATF','四路 · 边界关 ATF')],(8,))}
<p>条件残差对前文中心化并按均方根缩放，截断至 ±30，使用同一前文估计 OAS 收缩协方差，加 10⁻⁸I 取逆得 K。残差为 (zK)ᵢ/Kᵢᵢ，条件差分幅度在一阶差分上做同样运算再取绝对值。该方法去除了部分可预测的共同运动，但总体没有超越直接差分。</p>
<details><summary>输入组织、极性及视图对照</summary>
{overview([('before','等长前文单独输入'),('after','仅事件前段'),('history','固定 256 点前文'),('pair','等长前后'),('local','改用事件前 512 点标准化'),('polarity','标准化后整体反号'),('signAvg','正负两方向秩平均'),('residual','差分窗口重新推理'),('subtract','后段与前段独立 logit 作差'),('shift','对称窗减前文 logit')])}
<p>仅统一改变通道符号也造成较大差异。符号翻转保持原参考尺度并同时改变中心符号。差分窗口在独立参考的一阶差分上重新估计尺度，无参考时用相邻历史差分。方向可能有物理意义，不能事后逐来源选择方向。</p></details>
<h3>如果报警边界不精确</h3>
<p>将整起事件向前或向后整体平移 min(8,max(1,⌊L/4⌋)) 行，长度不变。模型的所有切窗、边界窗、历史统计和局部参考全部重算。仅在同一组可平移事件上对比，原目标不变。这是报警偏移压力测试，不包含漏报与误报。</p>
{shift()}
<h3>校正每个通道平时的得分偏好</h3>
<p>取 q=min(256,L) 点。在独立参考或 512 点前文中以等距起点抽取至多 32 个互不重叠的 q 点伪窗，与事件开头 q 点共享归一化和时间网格。按通道从事件前段 logit 减去背景的中位数，或计算经验上尾 −log[(1+#背景不小于事件)/(1+背景窗数)]。窗口不足会使尾部比较很粗。另一对照把对称窗前文下限改成 16 点，后文仍为 h。所有设置统一应用。</p>
{stress()}
<p>__STRESS__</p></section>
"""

    end=f"""
<section id="proxy"><h2>五 · 指标代理的退化主要发生在接收侧</h2>
<p>这里的 MSDS 单位为 10 个指标，直接服务面板为 8 个服务。577 起事件中 295 起只有 1 行，201 起为 2–8 行，81 起为 9 行及以上。495 起的目标集合恰好只有 mem.used_3。全局给某通道优先权会夸大成绩，所有方法均禁用这种信息。</p>
{proxy_table()}{proxy_balance}
<p>禁用 ATF 后的 MRR 提升约 16.37 个百分点，单改候选接收初态已经获得绝大部分增量。仅更换共享 K/V 的生成输入只有约 0.29 个百分点的提升。对 1 行事件，三种分辨率都只有一个 token，窗口中没有跨度可扩展，而投影和门仍在计算。即使绕过融合，295 个单点事件也没有一个首位命中。</p>
<p>原生有 399 次将 cpu.user_1 排在首位，绕过 ATF 后反而增加至 490 次。更高的 Recall@3 可以来自第 2、3 名，不能据此推断第一名偏好已经被修好。按之前同协议表格，GDN 的 MRR、Hit@1、Recall@3 为 78.79 / 70.54 / 82.08，与当前仍有明显差距。</p>
</section>
<section id="next"><h2>六 · 按可修复程度安排下一步实验</h2>
<h3>1　先修复相对排名，无需重新训练</h3>
<p>原生排名第 2–3 的 16 起可优先使用区间竞争。只允许事件内输入时，使用一轮扫描；有可信前文时，单独验证三轮四路。四路使 SWaT A24 首个目标由 43 升至 1，WADI A02 由 34 升至 1。SWaT A30 和 A41 则分别从第 2、3 降至第 5。对全部 15 起每个 patch 都不进前三的事件，四路只救回 6 起。禁止按文件从两方案挑最优。</p>
<h3>2　训练时给各轮直接监督，允许保留早期答案</h3>
<p>各轮产生 Zʳ∈ℝᴺˣᴾ，先用共享通道头读出，再以候选池化分数 sʳ 做损失。对一、二、三轮独立训练预算做对照，并在共享三轮模型中保留浅层输出。先测对各轮损失等权平均，再考虑学习一个全事件共用的轮次权重。可以输入候选间隔、前后轮排序一致性、有效块数和历史可用度。只用合成开发集决定是否允许早退，报告实际延迟及最坏退化。第一轮头投影复核通过，尚未验证重训一轮。</p>
<h3>3　把局部身份与跨通道上下文分开</h3>
<p>保留用于检测的原 ATF。定位端让候选从细尺度直连 H¹ 出发，给融合差分和关系流残差分别配独立门。系统证据仍可来自全尺度 PMA。以 Hʳᶜᵃ = H¹ + g ⊙ (Hᴬᵀᶠ − H¹) 为起点，门以有效支持长度、缺测率、跨尺度分歧及路由熵为输入。通过随机截短和支持掩码训练，避免把通道数或长度写成数据集开关。先比较常量门两端，再引入可学习门。</p>
<p>对 β 保留独立浮点量 dᵢₚ = log Nₚ + log Σᵥ wₚᵥ βᵢₚᵥ，w 为按有效证据归一化的时滞先验。均匀竞争时 d=0，单块时 d=log(Nₚβ)。对 d 做零初始化线性投影送入接收门，保留原 V 向量路径。若单块与多块开发集均无收益，则停用该投影。对稠密 GW 路由同时做错配时间块、随机独立供体与等能量假源对照，评估空读概率、有效供体数和真源命中，避免强制稀疏误伤共同故障。</p>
<h3>4　补足多目标排序与时间标签</h3>
<p>19 起多目标事件的四路 Recall@3 只有 33.33%，其余 56 起单目标为 73.21%。以三名为限的多目标平均理论上限是 97.37%。目前每个通道只有窗口级 BCE。若 aᵢ 是 log-mean-exp 聚合结果，则 ∂aᵢ/∂Zᵢₚ = softmaxₚ(Zᵢₚ)，某些真根因的弱片段难以获得梯度。建议在已知直接干预区间的合成数据上单独监督每个根因自己的活跃 patch，遮掉不可观测与系统传播标签不确定的位置。</p>
<div class="math">Lrank = mean over i∈Y, j∉Y of softplus(sⱼ − sᵢ)</div>
<p>保留原通道 BCE。在正负候选都存在的样本上先加上述成对排序，正根之间不互相压制。比较按轮共享监督、仅成对排序、仅片段监督与组合，单独看多根因 Recall@3。训练输入需要包含事件内截断、不同长度历史、触发提前与延迟、符号及单位变换。单独核查裁剪饱和。对于不可区分的候选，输出等价组和不确定性，可用时再引入控制指令、服务拓扑或干预日志。</p>
<aside>下一轮先在未参与选择的合成系统、设备和记录上确定配置，冻结后再做整记录留出。直接目标、指标代理、已知事件和报警触发四种口径分开。报告按来源最差表现、Top1 偏好、同分率、分层 Recall@3 与报警覆盖，不把本报告的探索最优当作验收阈值。</aside>
</section>
<section id="repro"><h2>复核材料</h2>
<p>相同训练快照，三组直接目标 420 窗，代理 702 窗。原生概率相对历史归档的最大绝对误差 {max(r['drift'] for r in records):.3g}。逐轮采集保证末轮 logit 与原函数严格相等，重算窗口池化误差不超过 5×10⁻⁶。另抽 12 起事件用真实截断与原三轮分别推理，24 次扫描读出与四路融合均复现。</p>
<p><a href="README.md">复现实验</a>　<a href="sync/audit.md">模型与训练审计</a>　<a href="src/frozen_inference.py">推理入口</a>　<a href="gpu/probe.py">逐轮与消融</a>　<a href="gpu/mechanism.py">路由与竞争</a>　<a href="src/history.py">历史信号</a>　<a href="src/readout.py">候选打分</a>　<a href="src/evaluate.py">评测</a></p>
<p><a href="results/metrics.csv">分来源汇总</a>　<a href="results/event_scores.csv">逐事件排名</a>　<a href="results/candidates.npz">逐通道分数</a>　<a href="results/mechanisms.json">路由与门值</a>　<a href="results/stress.csv">扰动逐事件</a>　<a href="results/depth_check.json">提前退出核验</a></p>
<p class="tiny">冻结模型，训练快照 SHA-256 <code>6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9</code>。干预仅用于分析固定权重依赖，不等价于重新训练或真实物理因果发现。输入权限、事件定义、上下文范围与代码均见随附说明。</p></section>
</main></body></html>"""
    return intro+depth+arch+explorer+pool+views+end
if __name__=='__main__':
    doc=page()
    doc=doc.replace('__STRESS__',read('interpretation.txt').strip())
    REPORT.write_text(doc,encoding='utf8')
