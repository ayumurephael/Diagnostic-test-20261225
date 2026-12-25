from pathlib import Path
import json,os
import numpy as np
import pandas as pd
os.chdir(Path(__file__).resolve().parent)
source=pd.read_csv('source_contribution.csv',index_col=0)
methods=pd.read_csv('methods.csv',index_col=0)
mass=pd.read_csv('mass.csv')
v=pd.read_csv('interventions.csv',index_col=0)
w=pd.read_csv('intervention_files.csv')
a=pd.read_csv('per_file.csv')
assert w.file.equals(a.file)
t=pd.read_csv('tail_rates.csv')
info=json.loads(Path('summary.json').read_text())
p=w.copy()
delta=(p.unsupported-p.self)*100
s=delta.groupby(p.source).sum().to_numpy()
sizes=p.groupby('source').size().to_numpy()
rng=np.random.default_rng(271828);j=rng.integers(17,size=(20000,17))
lo,hi=np.quantile(s[j].sum(1)/sizes[j].sum(1),[.025,.975])
sgn=2*((np.arange(2**17,dtype=np.int32)[:,None] >> np.arange(17))&1)-1
pval=np.mean(abs(sgn@s)>=abs(s.sum())-1e-10)
worst=delta.idxmin()
ci=dict(mean=delta.mean(),lo=lo,hi=hi,sign_p=pval,wins=int((delta>1.e-8).sum()),losses=int((delta< -1.e-8).sum()),worst_file=w.file.loc[worst],worst_pp=delta.min())
info.update(posthoc_interventions=v.to_dict('index'),unsupported_contrast=ci,spot_max_error=pd.read_csv('spot.csv').abs_error.max(),up_gate_flips=int(w.up_flip.sum()),down_gate_flips=int(w.down_flip.sum()))
Path('summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
def table(cols, rows):
    return '<div style="overflow-x:auto"><table><thead><tr>'+''.join(f'<th>{v}</th>' for v in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def bars():
    colors=['#153555','#245b85','#378eb4','#83b5cb','#f4ab52','#ca6128']
    lab=''.join(f'<span style="white-space:nowrap"><i style="display:inline-block;width:.9em;height:.9em;margin-right:.3em;background:{color}"></i>{2**i}×</span>' for i,color in enumerate(colors))
    out='<figure style="margin:1em 0"><div style="display:flex;gap:16px;flex-wrap:wrap;margin-bottom:12px">'+lab+'</div>'
    for grp,col,title in [('GHL','normal_pre_share','GHL 正常 · 前'),('GHL','normal_post_share','GHL 正常 · 后'),('GHL','event_pre_share','GHL 异常 · 前'),('GHL','event_post_share','GHL 异常 · 后'),('Other','event_pre_share','其他异常 · 前'),('Other','event_post_share','其他异常 · 后')]:
        levels=mass.loc[mass.group==grp,col].to_list()
        segments=''
        for i,(x,color) in enumerate(zip(levels,colors)):
            label=f'{x:.1f}%' if x>=13 else ''
            ink='#102c40' if i in (3,4) else 'white'
            segments+=f'<div title="{2**i}× · {x:.3f}%" style="overflow:hidden;text-align:center;font-size:12px;line-height:29px;height:29px;width:{x:.5f}%;color:{ink};background:{color}">{label}</div>'
        out+=f'<div style="display:grid;grid-template-columns:7.2em 1fr;align-items:center;gap:.6em;margin-bottom:.45em"><span style="font-size:.88em">{title}</span><div style="display:flex;border-radius:4px;overflow:hidden">{segments}</div></div>'
    return out+'<figcaption>分数总量中的倍率份额。仅统计触发强分支的 55 条序列，其中 GHL 有 23 条，其他来源有 32 条。先按文件和标签分别求每路分数之和占六路总和的比例，再按文件平均。悬停查看精确份额。这是输出分解，不能直接当成每路对 VUS-PR 的贡献。</figcaption></figure>'
def rows(names,source,fields):
    return [[label]+[f'{source.loc[k,col]:.3f}' for col in fields] for k,label in names]
def show(names):
    return table(['固定对照','全长 ↑','去重 ↑','来源宏均 ↑','去 GHL ↑','再去 Exathlon ↑'],rows(names,methods,['mean','dedup','macro','no_GHL','no_GHL_EX']))
def show2(names):
    return table(['强分支上的干预','全长 ↑','GHL ↑','Exathlon ↑','其他来源 ↑','去重 ↑'],rows(names,v,['overall','GHL','Exathlon','rest','dedup']))
potentials=[('base','等权 Softplus'),('mild','仅轻分支'),('strong','全文件走强分支'),('peak','仅正峰值'),('energy','仅静态能量'),('static','正峰值＋静态能量'),('self','现行自身校正')]
theory=[('self','现行自身校正'),('rms','典型块 RMS 归一 · 主对照'),('first','典型块一阶矩'),('risk','二阶矩 Markov 上界'),('mass','全序列 odds 除均值后求均值'),('unit','全序列对数矩单位化'),('rank','经验尾概率'),('leave','留一块尾概率'),('purge','留一块并排除邻域'),('gauss','正态位置与尺度'),('robust','中位数／IQR 正态尾'),('gumbel','Gumbel 极值尾'),('pot','95% 超额指数尾'),('bonf','Bonferroni 组合'),('cauchy','Cauchy 组合'),('evalue','混合 e 值')]
interventions=[('self','当前策略'),('all','六路都减扣'),('double','门槛加倍到 32,768'),('half','门槛减半到 8,192'),('smooth','按有效长度连续减扣'),('supported','只保留达标路的原值'),('cal_supported','只保留达标路的校正值'),('coarse','只保留 16× 与 32× 的原值'),('unsupported','只保留未达标路的原值')]
details=[('rank','全序列秩'),('leave','留一块'),('purge','留一块并排除邻域'),('gauss','正态尾'),('robust','稳健正态尾'),('gumbel','Gumbel 尾'),('pot','超额指数尾')]
rate_rows=[]
for k,name in details:
    f=t[t.method==k]
    rate_rows.append([name,f'{methods.loc[k,"mean"]:.2f}',f'{methods.loc[k+"_gate","mean"]:.2f}']+[f'{r:.2f}%' for r in f.fpr1])
ablation=[]
for d in [1,2,4,8,16,32]:
    ablation.append([f'{d}×',f'{methods.loc[f"only_{d}","mean"]:.2f}',f'{methods.loc[f"drop_{d}","mean"]:.2f}',f'{-methods.loc[f"drop_{d}","delta"]:.2f}',f'{100*a.loc[a.source=="GHL",f"only_{d}"].mean():.2f}',f'{100*a.loc[a.source=="GHL",f"drop_{d}"].mean():.2f}'])
srcrows=[[k,int(r.files),int(r['unique']),int(r.activated),f'{r.old*100:.2f}',f'{r.new*100:.2f}',f'{r.avg_pp:+.3f}',f'{r.total_pp:+.3f}'] for k,r in source.sort_values('total_pp',ascending=False).iterrows()]
html=f"""<section id="calibration">
<h2>跨倍率校正主要改变了哪些尺度参与决策</h2>
<p><strong>现在最有力的解释是隐式选择时间尺度。</strong>冻结 19k 的同一批输出，普通六路平均为 48.7661%，自身校正为 55.7915%。7.0254 个百分点的增量中，GHL 贡献 6.1375 个，占约 87.36%。去掉 GHL 后仍增加 1.0180 个百分点，再去掉 Exathlon 剩 0.5315 个百分点。这里是原始 logits 回放，官方重跑为 55.7912%。以下 VUS-PR 均按百分数列出。</p>
<h3>先拆开真实推理路径</h3>
<p>六路窗口内的 logit 先按位置求均值，1× 原位保留，其他倍率做 12d 最大覆盖。在每路原生网格上检查 ⌈T/d⌉ 是否至少 16,384 点。满足的路才有参考统计。把恢复后的行等分八段，每段分别求 max(z)、log mean exp(z)、log mean exp(2z)，三列分别取段中位数记作 H、U、V。若达标路的 exp(U) 均值大于 1，则整文件进入强分支。此时达标路用下式，未达标路原样参加最终平均。</p>
<p style="padding:.85em 1em;background:#eef5f7;color:#16314b;overflow-x:auto">z′ = z − max(H, 0) − softplus(V) × exp[−max(z − H, 0)]，各路对 z′ 取 Softplus 后等权平均。</p>
<p>另有 125 条走轻分支，其中 55 条无任何达标路。各行标准差除以六行标准差中位数（分母下限 10⁻¹⁰），仅对比值大于 1 的行把 logit 除以该比值。逐点取 Softplus 并排序，最小最大各占 10%，中间四项各占 20%。所以实际推理只有 55 条采用强分支的六路等权平均。</p>
{bars()}
<p>GHL 文件长度介于 175,001 和 200,001 点，始终只有 1、2、4、8× 达标。强分支对这四路的减扣中位数按文件平均分别是 3.83、10.08、11.11、8.12 个 logit 单位。16、32× 免于减扣，在异常点的合计份额从 66.98% 升至 98.59%，在正常点也从 21.75% 升至 97.05%。可见这项操作接近整路抑制。由于固定 H、V 下变换斜率在 H 以下为 1，在 H 以上为 1 + softplus(V) exp(H−z)，每路内部的严格次序保持不变，排序收益来自改变跨路竞争。</p>
<h3>固定强弱分支，直接干预每条路</h3>
<p>以下是观察份额后补做的探索。保留全部 125 条轻分支输出，只干预另 55 条。原值指未经减扣的 logit 经 Softplus 后平均。连续减扣以 min(1,⌈T/d⌉/16,384) 缩放同一行的峰值和能量扣分，原强弱分支保持不变。</p>
{show2(interventions)}
<p>在这个固定回放中，<strong>只保留未达标路达到 55.8922%</strong>，较现行多 {ci['mean']:.4f} 个百分点。来源整组重抽样的描述性 95% 区间为 [{lo:+.6f}, {hi:+.6f}]，来源符号交换 p={pval:.3f}。有 {ci['wins']} 条上升、{ci['losses']} 条下降，最差的 {ci['worst_file'].split('_')[0]}_GHL 下降 {abs(ci['worst_pp']):.2f} 个百分点。该干预只是机制反证，<strong>不宜据此更换上线策略</strong>。即使对六路都减扣，GHL 仍达 52.77%，表明关键是压低反复虚高的路，16×、32× 缺少参考并非必要条件。</p>
<details><summary>展开单路结果、删除一路与来源贡献</summary>
{table(['倍率','单独 ↑','删除后 ↑','损失（百分点）','GHL 单独 ↑','GHL 删除后 ↑'],ablation)}
<p>删一路时固定原门与尺度统计。强分支对余下五路平均，轻分支仍令两端各取中间项的一半权重并重新归一。单路结果使用恢复后的 logit。32× 单路全榜仅 35.37%，删除它的平均损失却最大。单路好坏与互补价值是不同问题。</p>
{table(['来源','文件','去重','强分支','原值 ↑','当前 ↑','来源内增量','全榜贡献'],srcrows)}
</details>
<h3>更强的统计假设有没有带来更高排名</h3>
<p>模型输出没有被证明是正确的后验对数几率。这里把 W=exp(z) 当作正量。主对照将达标路除以 max(1, exp(V/2))，相当于把典型块的均方根限制在 1 以内。更保守的对照利用对非负随机变量的 Markov 不等式，若二阶矩已知，将 W 除以 √(E[W²]/0.01) 后，超过 1 的概率至多 1%。实际用 exp(V) 估计典型块的二阶矩并禁止放大，正常分布未知，因此该界不能解释为实际误报保证。这三种典型块对照沿用原门和轻分支。</p>
{show(theory)}
<p>首轮固定对照中，没有统计替代超过现行回放。二阶风险对照为 54.8207%，主对照为 50.3747%。当候选对每路都强制做秩变换时，稳定低分、实际很少有证据的倍率也被赋予高排名，抹去了绝对强度信息。六路来自同一输入，恢复又引入长段并列，不能直接套用独立检验的 Fisher 零分布。</p>
<details><summary>展开尾部可靠性和全部估计器定义</summary>
<p>表中前两列为全长 VUS-PR。第一列始终使用该候选，第二列只在原强分支上使用候选。其余六列是把每路尾概率设为 ≤1% 时，标注正常点落入尾部的实际比例。逐文件计算再等权平均，不能用来解释当前自身校正输出的概率。</p>
{table(['映射','全用 ↑','仅强 ↑','1×','2×','4×','8×','16×','32×'],rate_rows)}
<p>全序列秩使用不小于当前值的样本比例，并列全计。留一块把八个连续块逐块拿出，参照集大小为 m，尾计数加一后除以 m+1。排除邻域再去掉该块两侧各 (2048+12)d 点，若无参照则置 1。该处理只能排除重叠感受野，不能消除时间依赖或参照中的异常。正态映射分别用均值和标准差，或中位数和 IQR/1.34898。Gumbel 用上下四分位距定尺度、中位数定位置。若尺度近零则回退到秩。超额法在经验 P95 以上用平均超额拟合指数尾并保留尾质量，以下沿用经验秩。</p>
<p>以上每路 p 截至 [10⁻¹⁵,1] 后取 −log(p) 六路平均。另用经验秩做 Bonferroni 的 −log min(1,6 min p)，Cauchy 的 mean tan(π(1/2−p))（去掉两端各 1/(2T) 的极端概率），或 mean(1/(2√p))。若 p 在零假设下超均匀，最后一种的期望至多 1，线性平均无须假定路间独立；当前时间样本未证实满足前提。全序列矩对照分别平均 W/mean W，或平均 Softplus(z−log mean W)。</p>
</details>
<h3>强门的作用大于动态减扣</h3>
{show(potentials)}
<p>动态减扣相对静态只增加 0.0205 个百分点，来源重抽样区间 [−0.024, +0.086]。若只把门控统计量移到最大值恢复之前，强分支从 55 条降到 36 条，翻转的 19 条全部来自 Exathlon，平均降至 55.2575%。若保留原门、仅改用恢复前的 H 和 V，则仍有 55.7827%。这说明最大值带来的变化主要经由路由判定传递。</p>
<p>再给所有恢复后 logit 统一加 1 或减 1，任何一路的时间顺序都没变，却分别有 18、24 条切换分支，降至 55.181% 和 55.218%。锁定原门后回到 55.645% 和 55.562%。这项平移干预定位了对绝对零点的依赖，不能代替原始传感器计量单位实验。</p>
<p><strong>下一步应把幅值校准和尺度可靠性分开学习。</strong>在独立合成训练数据中对单个底层窗口随机选择多个倍率，明确窗口对应的真实时间覆盖范围。用与最终解码目标一致的逐点监督训练；对每个倍率独立估计正常尾部和通道降采样损失，供可靠性门使用。对降采样已抹去短异常的路降低一致性约束，避免逼迫粗尺度复现不可观测的尖峰。分别留出来源和故障模板，先验收未校正、无路由单路和融合输出，再决定是否保留后校正。</p>
<details><summary>数据、显著性和复验范围</summary><p>180 条序列、17 个来源、164 组唯一输入，同一 SHA 只重算一次，主表按 180 文件均值。48 个首轮评分列含对照与重复项，另有 14 列干预含两列基准。周期沿用原始序列的官方估计，逐文件 MinMax 后使用 250 阈值的 VUS-PR。原有自身校正逐文件对照误差低于 10⁻¹⁰。抽查四条序列各六种方法与官方直接积分，最大差 约 3.33×10⁻¹⁶。每次整组重抽 17 个来源、保留原文件数，重复 20,000 次。首轮另枚举 2¹⁷ 个来源符号翻转并对相对现行的 47 次比较做 Holm 校正。未经校正的原值对现行双侧 p=0.102，来源较少且增益集中。符号交换假设配对来源差在零假设下可独立翻转，区间及 p 均是描述性诊断。先前方法已观察过本基准，去掉来源重算均值也不等于外部验证。</p>
<p>程序和数据表见 <code>cal/plan.md</code>、<code>cal/policy.py</code>、<code>cal/run.py</code>、<code>cal/intervene.py</code>、<code>cal/aggregate.py</code>、<code>cal/spot.py</code>、<code>cal/render.py</code> 及同目录 CSV。</p></details>
</section>"""
Path('section.html').write_text(html,encoding='utf-8')
print(ci)