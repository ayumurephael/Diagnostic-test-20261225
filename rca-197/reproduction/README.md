# 复现 MR-TRACE 19k 的 197 组根因定位实验

[实验配置](MRTRACE_RCA/docs/EXPERIMENTS.md) · [完整 197 行参数](MRTRACE_RCA/docs/jobs.csv) · [37 种校正](MRTRACE_RCA/docs/methods.csv) · [读出公式与示例](MRTRACE_RCA/docs/READOUT.md) · [选型约定](selection.md) · [验证记录](VALIDATION.md)

先从发布的派生结果复核。只有重新运行模型前向才需要原始观测、真实权重和模型依赖。所有命令保留 Python 断言。以下各节开头重置工作目录。

## 1. 离线快速检查

从仓库的 `rca-197/reproduction/MRTRACE_RCA` 执行，建议 Python 3.12。

```bash
python -m pip install -r requirements.txt
python run.py check
python prepare.py
python run.py test
python run.py agent --jobs all --grid pilot --dry-run
python -m app.priority results/wide --out local/contrast
```

`prepare.py` 自动发现仓库已有的 [rca/results](../../rca/results/)，校验 `records.zip` 与 `full_events.json` 后复制到本机 `archive/results/`。若单独复制本目录，请用 `python prepare.py --archive PATH`，其中 PATH 是这两个文件所在的目录。已有文件摘要不一致会停止，不会覆盖。最后一条命令从历史数组重建主对照的配对表和逐事件表。

| 入口 | 输入及输出 |
|---|---|
| `run.py test` | 覆盖全部窗口边界、37 个校正函数、48 个共用配置、900 个独立标量对照，并通过缓存重读调用正式评分 |
| `run.py prior --audit-ties` | 回放 [上一轮 4,674 项](MRTRACE_RCA/previous/README.md)，输出 `local/prior/`，逐项区分精确一致和近并列差异 |
| `run.py cpu --grid locked --out local/historical` | 在历史的 pair 与 polarity 两臂重算 148 个配置，输出 `local/historical/cpu/locked/` |
| `run.py cpu --grid wide --out local/historical` | 同样使用历史两臂，重算 10,560 个配置 |
| `run.py list --jobs all` | 列出每个实验臂的名称、阶段和目标。指定单个名称、阶段名或以逗号组合即可选取子集 |

## 2. 用发布的 197 组张量验证实验

从仓库 `rca-197` 执行。完整解包之前，可单独查询一条事件。分卷、文件与校验见 [数据指南](../data/README.md)。

```bash
python reproduction/MRTRACE_RCA/prepare.py
python data/rca_data.py query --download --arm polarity --event 0-000 --readout 4x8/lse4/max/ema60 --vectors
python data/rca_data.py unpack --download --output reproduction/MRTRACE_RCA/local
cd reproduction
python verify.py
python MRTRACE_RCA/recheck.py --grid pilot --jobs polarity
```

`verify.py` 验证历史采集环境收据、逐窗边界、代码字节摘要、原生末轮输出、缓存签名和各臂对照是否齐备。结果是 `analysis/tensors.csv`。未安装权重时它核对收据中记录的公开权重摘要。有本地权重时另验文件。旧两臂的 `local/cpu/{locked,wide}` 若存在，会按字节级数值相等要求核对其中数组。建议把重新计算的跨平台历史输出分开存放。

`recheck.py` 直接从张量重算每个事件的排名、前三、并列数、随机破平命中期望和指标，逐数组严格比较。默认只读，不修改发布文件。把 `--jobs polarity` 改为 `--jobs all` 核对整组。对 `locked`、`wide`、`deep`，all 指已经发布的四臂。全量深网格计算较慢，建议先查单臂。不同数学库可能改变浮点近并列的排序，遇到差异需保留差异并检查原分数，详见 [验证记录](VALIDATION.md)。

| 网格 | 范围 | 配置数 | 事件 × 配置 |
|---|---|---:|---:|
| pilot | 全部 197 臂 | 13,968 | 1,047,600 |
| locked | 四个固定对照 | 296 | 22,200 |
| wide | 同上 | 21,120 | 1,584,000 |
| deep | 同上 | 303,104 | 22,732,800 |

四臂为 `pair`、`polarity`、`pair_noATF`、`polarity_noATF`。各网格共享配置和样本，不能将这些计数当成独立样本数。直接根因共 75 起，MSDS 29 起、SWaT 35 起、WADI.A2 11 起，未纳入 577 起代理事件。所有实验沿用给定事件边界。MRR 为首个真根的倒数名次，Hit@1 检查第一名，Recall@3 用前三名中命中的直接目标数除以真根数。先在来源内平均，再等权平均三个来源。当前代码保存百分数，历史 `previous/runs` 原始数组采用 0 到 1。三条来源各来自同一记录，来源留出、事件族留出及配对重采样只能用于内部诊断。

## 3. 重建分析表

完整解包后从 `rca-197/reproduction` 执行。如使用外置缓存，环境变量 `RCA_LOCAL_ROOT` 指向同时含 `cache/` 和 `scores/` 的文件夹。分析程序把新表写在本目录下，不回写输入。

```bash
python analyze.py locked wide deep
python pool.py
python shortlist.py stability
python peaks/analyze.py
python peaks/verify_pilot.py
python peaks/conditional/conditional.py
python peaks/vote/vote.py
```

| 入口 | 输出 | 可核对的问题 |
|---|---|---|
| `analyze.py` | `analysis/main.json`、`contrasts.json`、各 `*_search.json` 等 | 先核对逐事件精确名次，再汇总方向、窗口、ATF、迭代干预、单一固定配置与留出选择 |
| `pool.py` | `analysis/temporal_control.csv`、`pooling_flips.csv` | 保持其他因子固定，只比较时间聚合 |
| `shortlist.py stability` | `analysis/shortlist/` | 锁定候选前缀后重排，分析偏移与相位扰动 |
| `peaks/analyze.py` | `peaks/p0/` | 四臂的通道峰值、轮次变化、真根排名及并列。加 `--archive` 可离线核验保留 ATF 的历史两臂，写到 `peaks/archive_check/` |
| `peaks/verify_pilot.py` | `peaks/p0/pilot_comparison.json` | 将有重叠的六条规则与 pilot 逐事件对照 |
| `conditional.py`、`vote.py` | 各自脚本目录的 CSV 和审计 JSON | 固定第一名的条件重排和单窗多读出投票 |

若需要从缓存重新生成单臂表，从 `rca-197/reproduction/MRTRACE_RCA` 执行。输出写到 `local/recomputed/`，不修改已解包的基准结果。

```bash
python run.py score --cache local/cache --out local/recomputed --grid pilot --jobs all
python -m app.compare local/recomputed/scores/pilot
python -m app.subgroups local/recomputed/scores/pilot
python run.py score --cache local/cache --out local/recomputed --jobs pair,polarity,pair_noATF,polarity_noATF --grid locked
```

将最后一条的 `locked` 依次替换成 `wide` 和 `deep` 即可重算其余网格。`app.compare` 和 `app.subgroups` 可对相应网格运行，生成 `paired/` 下的对照、变动事件、分层和三轮纠错表。四臂子集未包含全部历史控制臂，检查 `missing_controls.csv` 时区分子集和完整 pilot。需要扩展上一轮的绕过 ATF 网格时，参阅 [previous](MRTRACE_RCA/previous/README.md)。

## 4. 有授权观测时重新采集

从 `rca-197/reproduction/MRTRACE_RCA` 执行。请独立安装 CUDA 训练环境相匹配的 PyTorch 和 Triton。历史收据记录为 NVIDIA H100 PCIe、PyTorch 2.10.0+cu128、NumPy 2.2.6。`requirements-forward.txt` 给出参考依赖，和第 1 节离线复核环境分开安装。CPU 的合成前向只需能运行模型的 PyTorch、NumPy、SciPy、requests。

```bash
python -m pip install -r requirements-forward.txt
python prepare.py --weights
python run.py smoke --device cpu
python tests/shortlist.py
python run.py doctor --device cuda --data INPUT
python run.py collect --jobs anchor,atf --out local/fresh --device cuda --data INPUT
python run.py collect --jobs shift,shift_atf,phase,context,reference,sanity,factor,acer,route --out local/fresh --device cuda --data INPUT
python run.py score --jobs all --grid pilot --out local/fresh
```

- INPUT 表示已获得授权的评测目录。需含 `protocols/real/{msds-direct-service-logs,swat-thuml,wadi-a2}.json`。每份文件是单条记录组成的数组，`file` 指向 INPUT 下 `data/benchmarks/` 内文件，`sha256` 绑定观测，`columns` 给出候选列。协议摘要见 [params.py](MRTRACE_RCA/archive/gpu/params.py)。
- 另备面板可加 `--portable` 并将 INPUT 指向三份同名 `.npz` 的目录。每份包含 `x[T,C]`、`time[T]`、`reference[R,C]` 和无对象类型的字符串数组 `columns[C]`。列顺序、原始记录与行坐标必须匹配事件档案。参考为空可用 `[0,C]`，程序回退到起点之前的历史。禁止将替代面板当成原协议验证。
- `app/plan.py` 定义窗口与干预，`app/intervene.py` 临时修改指定模块，`app/collect.py` 采集并校验，`app/readout.py` 和 `app/experiment.py` 负责生成候选分数及标签评估。单窗口每个候选、每个块至少要有一个有效点。每个进程持有自己的 Predictor。`block` 是窗数 × 4 个状态 × 候选数 × patch 数，索引 0 为接收器更新前，1–3 为三轮更新后。常规读出只用 1–3。
- 归档全量前向使用节点调度、显存上限及重复参考的只读缓存。这里提供数值逻辑相同的单进程入口，去掉固定主机和排队逻辑。会检查面板、权重、软件版本、任务参数与缓存签名。已有同名缓存且签名不符时，请更换 `--out`。若主动使用 `--record-drift`，须单列报告差异。

## 来源

[Multi-resolution-TRACE 的模型源码](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/72e0d4cf4f1eb9121a50fea46529e33a5986919f) · [训练导出与校验](MRTRACE_RCA/weights/README.md) · [上游事件档案及协议](https://github.com/ayumurephael/Exp_RCA_20261219/tree/fc0cbcd6716f8a59d09856701829fd54727b8ef9)。保留模型与协议许可。仓库未包含原始观测、访问凭证或训练快照。
