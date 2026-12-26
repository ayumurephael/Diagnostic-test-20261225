# MR-TRACE 19k 单路根因定位实验

**[下载离线报告 · 约 605 KB](https://raw.githubusercontent.com/ayumurephael/Diagnostic-test-20261225/main/rca-197/report.html)** · [197 组对照表](results/all_arms.csv) · [复现实验](reproduction/README.md) · [按需取数据](data/README.md)

在浏览器中打开下载的 `report.html`，可直接检索实验名、事件、候选通道和名次升降。页面内置 197 组 × 2 个主要读出 × 75 个事件的查证表。需要点开报告里的相对路径时，使用[完整仓库](https://github.com/ayumurephael/Diagnostic-test-20261225/archive/refs/heads/main.zip)并保持目录结构。

## 先读结论

在给定故障边界的 MSDS 服务 29 起、SWaT 35 起、WADI.A2 11 起事件上，先在来源内平均，再对三来源等权。MRR 取第一个真目标排名的倒数，Hit@1 计算首位命中，Recall@3 计算真实目标中排在前三的比例。所有数值以百分数给出。

| 单路计算 | MRR ↑ | Hit@1 ↑ | Recall@3 ↑ |
|---|---:|---:|---:|
| 原方向、完整事件、原生末轮读出 | 35.49 | 21.17 | 32.72 |
| 原方向、对称窗、读出 A | 48.03 | 32.07 | 49.87 |
| 反号、对称窗、读出 A | 60.27 | 48.98 | 60.60 |
| 同上，仅绕过 ATF | 54.82 | 42.70 | 55.62 |
| 同上游反号对称窗，保留 ATF，仅复用首轮证据 | **61.74** | **51.08** | **60.92** |

A 在起点附近逐块扣除跨通道 LogSumExp 参考，再各通道取最大值，三轮按 0.60、0.24、0.16 融合。B 改为扣除第二名并用三轮等权。第一行和第二行同时改了窗口与读出，不能把差值归给某一个算子。最后一行保留三次状态更新，仅复用首次读取。与第三行比，首根名次 12 起上升，7 起下降，区间包含零。这里的干预和搜索共用这批记录，独立泛化仍需验证。

## 按问题定位

| 问题 | 入口 |
|---|---|
| 每个实验究竟动了什么 | [P0 的 8 个对照、P1 的 115 个扰动、P2 的 74 个内部干预](reproduction/MRTRACE_RCA/docs/EXPERIMENTS.md) · [参数表](reproduction/MRTRACE_RCA/docs/jobs.csv) · [读出公式](reproduction/MRTRACE_RCA/docs/READOUT.md) |
| 哪些事件改判 | [主对照逐事件](results/main_events.csv) · [名次和前三变化](results/changed_events.csv) · [时间聚合](results/pooling_flips.csv) |
| 搜索是否稳定 | [选择规则](reproduction/selection.md) · [留出评估](results/deep_holdout.csv) · [边界和扰动](results/stability.json) |
| 峰值为什么会变化 | [逐轮峰值](results/peaks/p0.md) · [条件重排](results/peaks/conditional.md) · [首位投票](results/peaks/vote.md) · [细表与短名单](results/details.zip) |
| 能否复算 | [验证记录与浮点差异](reproduction/VALIDATION.md) · [逐组张量校验](results/tensors.csv) · [代码](reproduction/MRTRACE_RCA/app) · [运行环境](results/runtime.json) |

## 按需取回

仓库保留报告、索引、分析表和可复现实验代码。重型输出放在 [Release](https://github.com/ayumurephael/Diagnostic-test-20261225/releases/tag/rca-197-19k-v1)，10 包共 263,086,230 字节。逐字节还原 15,873 个缓存和读出文件，可查询 338,488 个配置对应的 25,386,600 条事件读出，包含网格间重复。复用上级目录已有历史档案，不重复分发模型权重、授权原始数据或无关的异常检测实验。

在 `rca-197/` 目录安装[复现环境](reproduction/README.md)后，可用以下命令只查看一次实验的一起事件。最后一条只需下载约 9.2 MB。

```bash
python reproduction/MRTRACE_RCA/prepare.py
python data/rca_data.py query --download --group pilot --arm polarity --event 0-000 --readout 4x8/lse4/max/ema60
```

如需每个通道的分数，在查询命令后加 `--vectors`。下载和还原的 SHA-256 校验说明见[数据指南](data/README.md)。
