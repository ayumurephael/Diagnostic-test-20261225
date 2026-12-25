# MR-TRACE 19k · 根因定位实验与架构诊断

本目录归档冻结 MR-TRACE 第 19,000 步权重后的根因定位实验。实验追踪真实根因在哪一轮掉队，检验时间聚合会损失哪些二维证据，以及引入事发前信息后的增益能否跨来源保持。

**[下载交互报告](https://raw.githubusercontent.com/ayumurephael/Diagnostic-test-20261225/main/rca/report.html)** · [实验设计](PLAN.md) · [架构审计](sync/audit.md) · [时间聚合对照](pooling/README.md) · [结果字典](results/README.md) · [GPU 复现](gpu/README.md)

请将 `report.html` 保存到本地并用浏览器打开。图表数据已内嵌，可离线切换 75 起直接目标事件、四个阶段和任意候选通道。下载整个仓库还可以打开报告中的相对链接。

## 主要结果

事件边界已知。先在每个来源内对事件平均，再对 MSDS 服务注入 29 起、SWaT 直接目标 35 起、WADI.A2 直接目标 11 起等权平均。数值均为百分数。

| 输入与读出 | 实验键 | MRR ↑ | Hit@1 ↑ | Recall@3 ↑ |
|---|---|---:|---:|---:|
| 三轮原生 | `native` | 35.49 | 21.17 | 32.72 |
| 仅第一轮，保留原池化 | `r1` | 38.00 | 24.22 | 34.15 |
| 第一轮，事件内多时长区间扫描 | `scan1` | **40.99** | **25.37** | **42.13** |
| 旧三路，含历史 | `paired` | 51.66 | 33.93 | 57.62 |
| 三轮四路等权，含历史 | `four_native` | 59.38 | 42.62 | **64.85** |
| 四路，仅边界窗屏蔽关系流 | `four_noRelation` | **60.49** | **44.73** | 64.56 |

- **迭代深度。** 第一轮到第三轮，17 起事件首个正确目标前移，25 起后移，其余不变。直接比较第一轮与第三轮的宏 MRR 差值区间跨零。原模型只在末轮训练通道读出，提前退出不能代替不同深度的独立重训实验。
- **时间聚合。** `scan1` 在原事件内逐 patch 沿通道做 log-softmax，扫描长度为 2 的幂及完整窗口的连续区间，对每个长度的最大区间均分做跨候选秩变换，再等权平均。它不要求在原生标准化所需输入之外再提供历史。
- **额外历史。** `four_native` 融合第三轮区间扫描、以事件起点为中心的对称窗、原值变化稀有度与差分变化稀有度。把整个事件提前或推迟后，MRR 分别为 46.13 和 52.67。四路在 19 起多目标事件上的 Recall@3 为 33.33。
- **单块退化。** 只有一个有效证据 patch 时，ACER 的时间归一化会抵消此前的通道竞争。508 起单块事件的五种等价干预均与原生读出一致。不同候选仍可经特征、门与残差区分。

**MSDS 指标代理单独统计。** 577 起事件的原生 MRR 为 25.60，绕过 ATF 为 41.97。只读取参考伪窗、保留事件长度和时间网格的负对照也达到 62.06。550 起含同一目标。该结果用于揭示评测偏好，不计作模型提升。

19k 权重及方法已经利用这些基准开展过探索。推理规则不使用目标标签、文件名、通道身份或按来源选择策略。主结果、负对照和事后消融均保留，独立留出表现及真实报警链路尚待验证。

## 如何追踪一个事件

下文保留 12 月 19 日记录的字段定义。文件名以 [results/](results/) 为结果目录。离线统计脚本在 [src/](src/)，从冻结模型导出分数的脚本在 [gpu/](gpu/)。

* `records.zip` 包括 1,754 份窗口输出、150 份机制重放和 meta.json。前三面板各事件八种视图，指标代理两种。`block` 形状为 [窗口,4,通道,patch]，第二维依次是初始化、1、2、3 轮。`native` 使用原生函数输出。`norm` 记录本窗逐轮的输入状态、消息、GRU、FFN 增量和总增量二范数之和。`bounds` 为原始行号左闭右开。`mech/` 为等长前后、仅事件头段的双诊断，使用独立的原生复现检查。`history.json` 是位移和条件残差等逐候选历史统计。`stress.zip` 中每种压力测试 652 份，另含 24 次早退复核。
* `readout.py` 与 `pooling/rules.py` 处理模型已有矩阵，`history.py` 处理观测。`evaluate.py` 负责三源汇总、逐事件、所有候选、单块、交互图册。`extra.py` 重算参考负对照和窗口偏移，`stress.json` 继承相同重采样。指标均为 0–1，网页乘 100。`metrics.csv` 为整体和各面板方法表，`event_scores.csv` 为首个真根名次、三项指标和预测首名，`candidates.npz` 中 i_j_键名表示第 i 个面板（0 服务、1 SWaT、2 WADI、3 指标代理）、第 j 个事件和对应读出方法。候选顺序见 `records.zip/meta.json`。其它结果见 `summary.json`、`mechanisms.json`、`unit-support.json`、`stress.csv`、`stress_scores.npz`。`pooling/` 由历史归档独立复评，归档的三源扫描与部分历史规则经逐候选交叉验证。
* `PLAN.md` 描述诊断动机。`pooling/PLAN.md` 和 `pooling/MECHANISM.md` 记录读出对照。四路、跨尺度分解、边界扰动、保留竞争强度和负对照属于在已有反馈下追加的探索。所有候选同时应用同一种规则，未选择每个事件的最佳方法。`four_native` 与 `combined_step` 公式相同，保留两条键以便按消融维度索引。`early/late` 仅偏移历史统计起点。正式压力结果 `earlier/later` 平移整段并重跑模型。 `pair_mass` 为对称窗乘以有界 β 强度。`pair_mm1` 只截断 MM，`pair_r1` 只截断 ACER-GRU。`four_noRelation` 仅给对称窗的融合后特征后 256 维置零，然后重算 E 和接收端，详见 `gpu/probe.py 的 infer` 与 `src/readout.py 的 candidates`。

## 离线复核

使用 Python 3.10 或更高版本，在本仓库的 `rca/` 目录运行。无需 GPU、原始传感器序列或模型下载。

```bash
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py replay
```

`check` 核验原始结果包的 SHA-256、四个面板、逐事件聚合、提前退出记录、报告链接和交互图册。`replay` 从归档中的窗口分数及统计量在临时目录重算，核对 36,956 组主实验候选向量、5,741 组附加实验向量、事件排名、汇总和可视化数据。两种模式都保留归档原件。复核环境使用 Python 3.12、NumPy 2.5.4 和 SciPy 1.18.1。

```bash
python reproduce.py render
python reproduce.py browser
```

`render` 从已发布结果重新生成 `rca/` 目录的报告。`browser` 可选，需要已安装 Chrome 或 Chromium，可通过 `CHROME_BIN` 设置可执行文件。报告的说明文字和案例结论针对这次冻结实验，不能直接移用到另一组权重。

## 目录导航

| 目录 | 内容 |
|---|---|
| [src/](src/) | 冻结推理、历史统计、读出方案、指标计算、配对重采样和报告生成 |
| [results/](results/) | 窗口输出、全部候选得分、事件级结果、三来源及代理汇总、参考负对照和压力测试 |
| [gpu/](gpu/) | 原始观测重放、逐轮捕获、ACER 与 GW 路由干预、ATF 消融、早退验证及多卡启动 |
| [pooling/](pooling/) | 17 种时间读出规则、2×2 机制分解、原方案锁定摘要与独立复算输入 |
| [sync/](sync/) | 模型与训练代码审计、单支持梯度、稀疏性、噪声和事件结构探针 |
| [templates/](templates/) | 交互式二维矩阵、逐轮曲线、样式和压力测试解读 |

## 使用冻结权重

模型依赖 [Multi-resolution-TRACE 固定提交](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/72e0d4cf4f1eb9121a50fea46529e33a5986919f) 与 [MR-TRACE-19k 权重](https://huggingface.co/ayumurephael/MR-TRACE-19k)。将模型源码目录、本仓库的 `rca/` 和 `rca/src/` 加到 `PYTHONPATH`。模型输入为 `x[T,N]`、对应时间戳 `time[T]`、半开区间 `[a,b)`，可选 `ref[R,N]`。

```python
from shifted_attention.evaluation.inference import Predictor
from frozen_inference import diagnose

net = Predictor("/path/to/MR-TRACE-19k.pt", "cuda")
scan1 = diagnose(net, x, time, a, b, ref, depth=1, with_history=False)["scan"]
four_native = diagnose(net, x, time, a, b, ref, depth=3, with_history=True)["level_step"]
```

返回的是候选排序分数。推理入口会在一次调用中暂时替换读出函数，请使用独立的模型实例并避免并发调用。该诊断要求每个候选在每个 patch 至少有一个有效观测。完整消融见 [GPU 实验](gpu/README.md)。

本仓库保留原有 [Apache-2.0 许可](../LICENSE)。外部模型、权重和数据分别遵循各自条款。仅收录派生实验资料，受限数据的原始观测和授权文件需由使用者自行取得。
