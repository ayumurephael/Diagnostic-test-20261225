from pathlib import Path
import pandas as pd
import numpy as np
import json
d=pd.read_csv('census.csv');paths=pd.read_csv("paths.csv");a=pd.read_csv('paired_results.csv')
b=a.pivot(index="file",columns="method",values='pr')
r=paths.query("group=='real'")
p=r.median(numeric_only=True)
z=pd.read_csv('zoom.csv').set_index('method')
q=pd.read_csv('zoom_d.csv')
zoom=np.load('zoom.npz')
assert len(b)==16 and a.shape[0]==96
u=d.groupby('d').sum(numeric_only=True)
s=d.groupby('source').sum(numeric_only=True)
def tb(headers,rows):
    return '<div style="max-width:100%;overflow:auto"><table><thead><tr>'+''.join('<th>'+i+'</th>' for i in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(i)+'</td>' for i in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def census(dt):
    return tb(['分组','窗数','窗×通道','常量','IQR 为零且有变动','小正 IQR','含固定除数的窗占比'],[(k,f'{o.windows:,}',f'{o.units:,}',f'{o.constant:,}',f'{o.zero_var:,}',f'{o.tiny_var:,}',f'{o.affected/o.windows:.1%}') for k,o in dt.iterrows()])
def bars():
    cols=[('values_only','只换值槽'),('stats_only','只换统计槽'),('t_only','只换时间流'),('c_only','只换关系流'),('only1','只换内部 1×'),('only8','只换内部 8×'),('only32','只换内部 32×'),('total','完整输入换单位')]
    return '<figure style="margin:24px 0"><figcaption>20 个真实窗口 · 逐点 logit 绝对变化均值的中位数</figcaption>'+''.join(f'<div style="display:grid;grid-template-columns:9em 1fr 4em;gap:8px;align-items:center;margin:8px 0"><span>{name}</span><span style="background:#eaf0f6"><span style="display:block;height:14px;background:{color};width:{p[key]/p.total*100:.2f}%"></span></span><b>{p[key]:.4f}</b></div>' for (key,name),color in zip(cols,['#558dbd']*2+['#18847a']*2+['#7864b0']*3+['#233953']))+'</figure>'
def chart():
    y=zoom['y'];start=np.flatnonzero(np.diff(np.r_[0,y])==1);end=np.flatnonzero(np.diff(np.r_[y,0])==-1)+1
    svg='<svg style="width:100%;height:auto" viewBox="0 0 940 388" role="img" aria-label="SMAP 166 真实事件及三组分数"><rect width="940" height="388" fill="white"/>'
    X=lambda t:150+760*t/len(y)
    for i,(name,key,c) in enumerate([('原单位','base','#25638e'),('仅首列 ÷1024','c0','#be563e'),('替代归一 ×0.001','eq_milli','#008673')]):
        base=112+115*i
        for l,h in zip(start,end):svg+=f'<rect x="{X(l)}" width="{X(h)-X(l)}" y="{base-90}" height="90" fill="#f7ded6"/>'
        v=zoom[key];mx=v.max()
        path=' '.join(f'{X(int(t)):.1f},{base-88*v[t]/mx:.2f}' for t in range(len(y)))
        svg+=f'<g font-size="14" fill="#203651"><text x="6" y="{base-50}">{name}</text><text fill="{c}" x="6" y="{base-28}">{z.loc[key,"pr"]:.2%}</text><text x="147" y="{base-79}" text-anchor="end">{mx:.2f}</text><text x="147" y="{base}" text-anchor="end">0</text></g><path d="M150,{base} h760" stroke="#bccad3"/><polyline points="{path}" stroke-width="1.4" fill="none" stroke="{c}"/>'
    for t in [0,1000,2000,3000,4000,len(y)-1]:svg+=f'<text fill="#475669" x="{X(t)}" y="365" text-anchor="middle" font-size="14">{t}</text>'
    return '<figure style="margin:1em 0">'+svg+'</svg><figcaption>SMAP 166 · 横轴为时间点，粉色表示真实异常，左列为 VUS-PR。纵轴为各自从 0 到最大值的整序列分数。</figcaption></figure>'
methods=dict(base='发布版 · 原单位',down='发布版 · ÷1024',up='发布版 · ×1024',eq='IQR + RMS',nz='IQR + 非零偏差中位数',std='总体标准差')
table=tb(['同批配对实验','均值 VUS-PR ↑','较原单位 (pp)','胜 / 平 / 负','ρ 中位数'],[(name,f'{b[k].mean():.3%}',f'{delta.mean()*100:+.3f}',f'{sum(delta>1e-10)} / {sum(abs(delta)<=1e-10)} / {sum(delta< -1e-10)}',f'{a[a.method==k].rho.median():.3f}') for k,name in methods.items() for delta in [b[k]-b.base]])
cases=tb(['文件','原单位','÷1024','×1024','IQR + RMS','IQR + 非零中位','标准差'],[(f.split('_id_')[0],*[f'{o[k]:.2%}' for k in methods]) for f,o in b.iterrows()])
per_d=pd.concat([pd.read_csv(f) for f in sorted(Path('cases').glob('*.csv'))])
assert len(per_d)==576
dispersion=per_d.groupby(['file','method'])[['logit_mean','logit_sd']].std(ddof=0)
dispersion.to_csv("cross_scale.csv")
disp=dispersion.groupby(level=1).median()
d1=per_d[per_d.d==1].groupby('method').view_mae.median()
drift=tb(['处理','六倍率均值的离散度 ↓','六倍率标准差的离散度 ↓','1× 对原单位 logit MAE'],[(name,f'{disp.loc[k,"logit_mean"]:.4f}',f'{disp.loc[k,"logit_sd"]:.4f}',f'{d1[k]:.4f}') for k,name in methods.items()])
summary=dict(per_source_count=int(a.source.nunique()),cross_scale_median=disp.to_dict(),census=d.sum(numeric_only=True).to_dict(),files_with_fallback=int((d.groupby('file').affected.sum()>0).sum()),n_sources=int(a.source.nunique()),n_files=len(b),subset_mean=b.mean().to_dict(),real20_median=p.to_dict(),sm166=z.pr.to_dict(),max_abs_eq_mae=r.eq_mae.max(),max_h100_diff=float((a[a.method=='base'].pr-a[a.method=='base'].h100_pr).abs().max()))
Path('summary.json').write_text(json.dumps(summary,indent=2))
text=f'''<section id="unit"><h2>计量单位能改写同一条序列的异常排名</h2>
<p>调整一个通道的计量单位，保留时间点、其余通道和标签，模型也会改变判断。最明确的反例是 SMAP 166。单独将首个测量通道除以 1,024，VUS-PR 从 <strong>94.83% 降至 1.33%</strong>。其余 24 个通道均为常零，单独调整这些通道仍为 94.83%，这是负对照。全通道改为现实中常见的 ×0.001 时也只有 {z.loc["milli","pr"]:.2%}。这是检查完配对结果后定位的案例。</p>
{chart()}
<p>这个案例还有一层含义。按每窗每通道检查，首列在 1× 视图的原始 IQR 范围是 {q[(q.d==1)&(q.k=="base")].iqr_min.item():.4g} 至 {q[(q.d==1)&(q.k=="base")].iqr_max.item():.4g}。除以 1,024 后，{q[(q.d==1)&(q.k=="all")].n_sub.item()} / {q[(q.d==1)&(q.k=="all")].N.item()} 个窗落入固定除数分支。原尺度在恢复前的平均 logit 绝对变化已达到 0.4692。该尺度根本没有 12d 最大值操作。该序列只有 4,453 点，也不会触发需要至少 16,384 点的长序列校准分支。它使用的是限制过宽 logit 分布、再对两端各减半权重的短序列融合分支。</p>
<h3>固定阈值怎样破坏单位不变性</h3>
<p>记四分位距为 q，分母为 s。对 x′=ax+b，a&gt;0，理想情况下中位数变为 a·median(x)+b，q′=a·q。消去 b 后，未裁剪的标准化结果会乘上 a·s(x)/s(x′)。只有 s(ax+b)=a·s(x)，这个比例才恒为 1。</p>
<p>当前 q&lt;0.001 时 s=1，0.001≤q&lt;0.001349 时 s=0.001，之后才是 q/1.349。恰好跨过第一条边界，分母会突然缩小 1,000 倍。即便一直停在 q=0，只要窗口存在少量跃迁，缩放也会直接改变这些点的幅度。±30 裁剪还可能让不同脉冲饱和。恒定窗口减中位数后全零，应单独计数。</p>
<h3>完整 180 条的暴露范围</h3>
<p>逐文件按 1、2、4、8、16、32 倍分块，窗长 2,048、步长 512，保留末端对齐窗及短序列。共 73,181 个窗，894,226 个窗与通道的组合。剔除 135,600 个恒定组合后，有 160,052 个零 IQR 与 4,870 个小正 IQR 组合使用固定除数 1。另外 1,153 个落入 0.001 下限。<strong>122/180 条文件、{29646/73181:.1%} 的窗口</strong>至少有一个仍有变动的通道使用除数 1。表内“小正”指 0&lt;q&lt;0.001。计数含重叠窗和清单重复项，适合衡量模型接触频率，不能作为独立样本数。</p>
{census(u)}<details><summary>展开 17 个来源</summary>{census(s)}</details>
<h3>在冻结网络中分离传播路径</h3>
<p>在 22 个指定文件中，20 个找到了合格的 512 点窗口。取首个具有“非恒定且 IQR=0”通道的非重叠窗口，按 |log₂(最大绝对偏差)| 最小选择合格通道，单独乘 16。选择过程不看异常标签。用 FP32 单窗跟踪到细尺度 logit，在进入 tokenizer 前或 ATF 前用未改单位时的表征替换指定槽位。每组只允许图中标注的输入或特征发生变化，保留其余特征和下游权重。</p>
{bars()}
<p>原值路径会把幅度带到 patch。显式统计路径还从归一后的原生序列上按 8、64、256 点提取均值、标准差、最小、最大、一阶和二阶平均绝对差分、中位数与 IQR，直接进入投影。即便 8× 和 32× 的池化值看似平稳，统计槽仍可保留跳变。三组投影输出的 RMS 差中位数依次为 {p.token1:.3f}、{p.token8:.3f}、{p.token32:.3f}。</p>
<p>时间流在每层经过时间注意力和 FFN。GW-SRSA 读取该流、更新关系流，时间流仍可独立进入 ATF 和逐点解码器。把两边的关系流都置零，logit 差中位数仍达 {p.no_rel:.4f}。因此只修路由不足以保证单位不变。两条流在读出端有非线性交互，各柱不可相加，钳制实验的大小也不等于各模块的性能贡献。</p>
<p>另做 4 个随机种子的 512×8 合成对照。第一通道在 6 段各 8 点上由 0 切到 1，幅度乘 16 后没有触发裁剪，logit 差的中位数仍为 {paths[paths.group=="sparse"].total.median():.4f}。仅加 32 的偏移、对常量变换单位、对普通连续通道作 16x+32 三组对照均为零。由此可以排除仅由浮点噪声或裁剪造成的解释。</p>
<h3>替换分母能修复不变性，也会改变检测信号</h3>
<p>冻结同一套 19k 参数，对 {len(b)} 条来自 {a.source.nunique()} 个来源的完整序列做配对前向。前两种替代均在 q&gt;0 时直接除以 q/1.349。q=0 时，第一种除以相对中位数的均方根偏差，第二种只取非零绝对偏差的中位数。恒定通道始终输出 0。第三种固定以中位数居中，除以相对均值的总体标准差。其余推理步骤一致。</p>
{table}<details><summary>展开逐文件 VUS-PR</summary>{cases}</details>
<p>每个候选在 ×1,024 和 ÷1,024 的归一输入逐位核验均相同，故复用重复前向。真实 20 个单通道窗口采用第一种替代后，最大配对 logit MAE 为 {r.eq_mae.max():.2g}。SMAP 166 中同一替代在原单位、×0.001、×1,000 下均为 92.20%。它解决了该例的稳定性问题，同时也低于原单位的 94.83%。缩放压力测试反映敏感性，不能用表现更好的单位作为逐文件选项。</p>
<h3>修复单位敏感性后，倍率间差异是否消失？</h3>
<p>逐文件先在每个倍率自身的时间轴上计算恢复前 logit 的均值和总体标准差，再分别求这六个数的总体标准差。下表报告 16 文件中位数。离散度小表示分布的相应矩接近，并不意味着检测更准确。</p>
{drift}
<p>IQR 与 RMS 组合让输入对上述换算保持稳定，但在 16 个文件中仅有 7 个文件的均值离散度下降。替换后的中位数为 0.3389，仍接近原始的 0.3511。即使全部改用标准差归一，离散度也没有消失。单位敏感性可以解释一部分个案，不能独立解释倍率间差异。详情见 <code>unit/cross_scale.csv</code>。</p>
<p>这组配对结果使用 A100、BF16、PyTorch 2.2.1 的兼容路径。沿用已发布分支的六倍率、12d 和同一分数函数，按原始周期调用 RangeAUC_volume_opt，250 个阈值。原单位与已发布 H100 逐文件 VUS-PR 最大差为 {100*summary['max_h100_diff']:.4f} 个百分点。文件按来源和算量选取，不外推到全榜。换成 RMS 会把出现比例为 p 的等幅脉冲标准化到 1/√p，可能放大稀有噪声。非零中位数对微小量化噪声敏感。建议训练和推理同步替换，并保留无量纲占空比、转移率，防止丢掉有用状态信息。</p>
<p>复核文件位于 <code>unit/</code>。<code>census.py</code> 审计全体窗口，<code>paired.py</code> 和 <code>measure.py</code> 做完整推理和计分，<code>paths.py</code> 做分支干预，<code>zoom.py</code> 定位单通道反例，逐文件结果见 <code>paired_results.csv</code>，其余原始记录为 <code>census.csv</code>、<code>paths.csv</code>、<code>zoom_d.csv</code>。</p></section>'''
Path('section.html').write_text(text,encoding='utf-8')
print(summary)
