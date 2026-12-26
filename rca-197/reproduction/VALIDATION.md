# 发布前复核记录

本次直接使用待发布目录的隔离副本，输入为历史事件归档、真实采集的缓存和结果、公开 19k 权重。CPU 环境为 Python 3.12.14、NumPy 2.5.4、SciPy 1.18.1、PyTorch 2.15.0+cpu。没有重新采集原始观测、更新权重或增加实验臂。

| 核验 | 本机实测 |
|---|---|
| `prepare.py` | 历史 `records.zip` 与 `full_events.json` 均与原始档案 SHA-256 一致 |
| `run.py test` | 37 个校正函数、48 个交集规则、900 个独立事件对照、197 种窗口及缓存评分路径通过 |
| `run.py agent --dry-run --jobs all --grid pilot` | 197 臂，14,775 份事件包，13,968 个读出组合，1,047,600 个事件与配置配对 |
| `verify.py` | 197 臂、14,775 份事件包、16,155 个模型窗口通过，原生 LogMeanExp 的最大绝对误差 6.531 × 10⁻⁷，带上游对照的最大绝对差 0。检查了已保存的两臂 CPU 档案及磁盘权重 |
| `recheck.py --jobs polarity` | 从真实缓存重算该臂 72 个配置 × 75 起事件，5,400 项的完整数组严格一致 |
| `analyze.py locked wide deep` | 从已发表的逐事件结果重新按名次和前三重算指标，四臂 deep 303,104 个组合。三指标均值最高为 `polarity/4x8/lse4/max/ema60`，MRR 60.27169%、Hit@1 48.97746%、Recall@3 60.60208% |
| `pool.py`、`shortlist.py stability` | 384 组时间聚合比较、3,025 条首位命中变化记录，及固定前缀的重排、留出与扰动检查通过 |
| `peaks/analyze.py` | 历史两臂 80,880 条、四臂 161,760 条候选轮次校正记录，共四臂 3,264 条直接目标与规则配对 |
| `peaks/verify_pilot.py` | 4 臂 × 450 个事件与方法配对，最大误差 0 |
| `conditional.py`、`vote.py` | 通过 1,500 项条件重排和 2,100 项投票结果核对 |
| `tests/shortlist.py`、`run.py smoke --device cpu` | 375 项 NumPy、75 项 PyTorch 前三复核、4 次公开权重合成输入前向、干预恢复与分块捕获通过 |

此处区分两种检查。`analyze.py` 用已存逐事件名次和前三复核所有选型表。`recheck.py` 重新从逐块张量生成分数，本轮仅实跑 pilot 的 polarity 臂。未从头重算全部 deep 读出，也未在本次发布时启动 GPU 采集。

## 历史读出的浮点差异

归档原值保留。重放旧网格时，少量非主规则的近并列候选顺序随数值路径而变，主要规则和上述三指标不受影响。未按测评标签更换规则、修改并列顺序或重写任何归档。

- `run.py prior` 严格模式检测到六个事件与规则组合不同，见[逐条记录](MRTRACE_RCA/previous/runs/tie_audit.csv)。在 4,674 × 75 × 3 个指标中，唯一改变的是 SWaT A14 的一个 MRR，首个真根由第 44 到第 43。其余五个差异来自 A30 的前三并列顺序或并列数，指标不变。原 15 项逐事件控制及 7 条独立实现复核通过。
- `run.py prior --audit-ties` 仍对全部数组比较，遇到差异重算该事件候选原分数。检查旧首个真根和旧前三各自能否占据对应名次，并校验两版指标。容许的分数绝对误差为 `32 × float64.eps × max(1, max(abs(score)))`，本机六条分差均为零。核验通过时仍会警告并输出 CSV。严格模式不接受任何名次差异。
- 独立重算旧两臂 `cpu --grid locked` 和 `wide`。locked 中 A14 的 `pair/4x8/lse0.5/max/ema60` 出现同样的 44 → 43，A30 的 `pair/4x8/lse1/max/ema60` 第三候选分差为 2.22 × 10⁻¹⁶。wide 中 A03 的 `pair/1x2/lse4/top2/r3` 和 `pair/1x2/lse4/run2/r3` 首个真根分别从 23、22 变为 21、20，相应名次分差均为零。两网格的 Hit@1 和 Recall@3 均未发生改变。请把这些复算结果保存在单独目录。

## 溯源摘要

| 内容 | SHA-256 |
|---|---|
| 采集代码，原字节、相对路径与固定顺序 | `9de4cbdb7077043061b4a78b2be7f39cbc73db0d1f47eb8cc505dad6fc936e0d` |
| 历史 `records.zip` | `0a8c640f08fca9cb56df2ef5cdd57a02082c8dfb6c22d3e8bffd6bdf6caa32fc` |
| 历史 `full_events.json` | `170f59daf9fdc6973ac75afc834a78ae6ac68e3a4a420084271bcb63db507fe2` |
| 实际验证的公开权重 | `85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324` |

采集摘要覆盖 `app/*.py`、`model/**/*.py` 和 `previous/single_pass.py`，共 36 个原始文件。运行入口、说明、验证与分析脚本另外适配了公共目录结构。采集代码按 Linux 相对路径核验，重新采集时应使用新的缓存位置，避免混用不同环境签名。
