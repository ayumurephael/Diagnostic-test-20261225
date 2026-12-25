# 归档结果与实验键

原始观测没有收入仓库。以下文件保存复算指标所需的派生数据，字节校验清单为 [SHA256SUMS](SHA256SUMS)。主协议已知事件边界，未评估事件发现率。MRR 为第一个真目标名次的倒数，Hit@1 为首选是否为真目标，Recall@3 的分母是事件全部真目标数。并列时使用版本、记录和候选 ID 的固定 SHA-256 升序。除 historical.csv 和 tables.txt 按百分数显示外，数值型指标默认在 0 到 1 之间。

| 类别 | 文件 | 内容 |
|---|---|---|
| 基准 | [metrics.csv](metrics.csv) · [summary.json](summary.json) · [tables.txt](tables.txt) | 直接目标 85 个主实验键、代理 53 个。汇总含对原生的配对胜负数与分层 bootstrap 区间 |
| 事件 | [event_scores.csv](event_scores.csv) · [events.json](events.json) | 各事件的目标、赢家、首个真目标名次和各读出指标，以及逐轮范数、名次与间隔 |
| 候选 | [candidates.npz](candidates.npz) · [history.json](history.json) | 36,956 组主实验向量及每个候选的历史统计 |
| 模型前向 | [records.zip](records.zip) | 1,754 份输入视图、150 份机制实验和事件元数据。原生窗口含直接目标 420 窗及代理 702 窗 |
| 机制 | [mechanisms.json](mechanisms.json) · [unit-support.json](unit-support.json) · [depth_check.json](depth_check.json) | ATF 门、供体数量、上下文余弦，508 个单块对照及 24 次真实早退核验 |
| 压力 | [stress.zip](stress.zip) · [stress.json](stress.json) · [stress.csv](stress.csv) · [stress_scores.npz](stress_scores.npz) | 边界平移、前文下限、背景伪窗和校准，5,741 组新增向量 |
| 全量 | [full_events.json](full_events.json) | 合并后每个直接事件 100 个方法键，每个代理事件 61 个。某些键用于交叉核验，相同算法可能存在别名 |
| 展示 | [atlas.json](atlas.json) · [historical.csv](historical.csv) | 75 个事件的代表窗可视化及 16 个历史外部方法。可视化舍入至 4 位，复算使用完整精度 |

## 读取候选得分

`i` 依次取 0、1、2、3，分别为 MSDS 服务、SWaT、WADI.A2、MSDS 指标代理。`j` 为面板内从 0 起算的事件序号。`records.zip` 内的 `meta.json` 给出每个事件的候选次序。每份原生 block 的维度为窗口 × 4 个阶段 × 候选 × patch。更新前为第 0 阶段。

```python
import io, json, zipfile
import numpy as np

with zipfile.ZipFile("results/records.zip") as z:
    roster = json.loads(z.read("meta.json"))
    case = next(e for e in roster if e["i"] == 1 and e["event"] == "A36")
    key = f"{case['i']}-{case['j']:03d}-base.npz"
    with np.load(io.BytesIO(z.read(key)), allow_pickle=False) as f:
        print(f["block"].shape)
with np.load("results/candidates.npz", allow_pickle=False) as f:
    scores = f[f"{case['i']}_{case['j']}_four_native"]
    print(dict(zip(case["candidates"], scores)))
```

## 实验键索引

- `r0/r1/r2/native` 分别为 ATF 后、第一轮、第二轮、第三轮。`scan0…scan3` 对相应二维分数作相对证据区间扫描。
- `noCarry/noGRU/noFF/noMessage/fixedRead/noLag/noCompetition/uniform/reverseKV` 修改记忆、更新、消息或时序注意力。`noATF/fineQ/fineKV/noRelation/noTemporal/noStats/noRouting` 分离候选侧、系统证据侧和两条流。
- `pair` 是对称边界窗，`after` 是事件前段窗。`pair_mass` 改变归一化后的注入强度，`pair_mm1` 只截断路由 MM，`pair_r1` 只截断 ACER-GRU。`before/history/local/residual/polarity` 对比前文、参考和输入变换。
- `paired` 为旧三路。`four_native` 与 `combined_step` 等价。`four_noRelation` 只将对称边界窗 ATF 后的关系半部置零，随后重算系统证据及接收端。`four_noATF` 只让该窗使用细尺度。四路及统计对照见 [readout.py](../src/readout.py)。
- `early/late` 只移动统计量起点。`earlier/later` 同时移动事件起止并重新推理。`placebo` 仅用参考窗分数作为负对照，`centered/pval` 为去背景对照。详见 [extra.py](../src/extra.py)。
- 置信区间以种子 17 在各来源内按事件配对重采样 10,000 次。每个来源只有一条记录，不应把这个区间当作跨系统泛化保证。
