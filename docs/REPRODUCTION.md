# 离线复核、完整重跑与来源

[返回首页](../README.md)　·　[实验与证据索引](EVIDENCE.md)

## 选择复核深度

在仓库根目录使用 Python 3.10 以上版本。首次安装后，前三项只读取仓库内的文件。请保留 Python 的断言检查，不要使用 `-O`。

```bash
python -m pip install -r requirements.txt
python tools/verify.py
python tools/verify.py --rebuild
python tools/verify.py --replay
```

| 命令选项 | 复核内容 |
|---|---|
| 默认 | 压缩包 CRC 和文件指纹、两份主报告的链接、180 个异常检测文件和 1,080 路记录、四组路由矩阵、时间池化不变量、652 起事件的面板汇总与 75 个交互案例 |
| `--rebuild` | 在临时目录运行 [build.py](../architecture/build.py) 与 [render.py](../rca/src/render.py)，核对重新生成的 HTML 文本。架构报告会读取原有三个章节片段 |
| `--replay` | 从两份根因分数包和历史统计量复算主实验与附加实验，核对 36,956 与 5,741 组候选向量、逐事件名次、汇总及案例数据 |

两项可选参数可以同时使用。复核未重新训练模型，也不需要重新请求数据集。若只关注根因实验，可进入 `rca/` 后运行 `python reproduce.py check` 或 `python reproduce.py replay`。独立的[时间聚合实验](../rca/pooling/README.md)另带四份派生输入及其哈希。

## 从原始输入重新前向

| 入口 | 需要另行提供的输入 |
|---|---|
| [架构核心实验](../architecture/README.md) | [固定模型源码](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/556e27debad99c552b36abae6d092ef274215bec)、[检测接口](https://github.com/ayumurephael/TSB-AD/tree/2f1dde402ded4b2e8ca77703b7bd53e97c9bf102/TSB_AD/models)、19k 权重、TSB-AD-M 文件和合成数据发行版 |
| [路由探针](../architecture/sg/README.md) | 结构世界回放凭证、物理通道至导出通道的映射、权重及真实数据。冻结主干的源码快照在 [sgmodel.tar.gz](../architecture/sg/sgmodel.tar.gz) 中 |
| [单位干预](../architecture/unit/README.md) | TSB-AD-M 原始输入、19k 权重、参考得分及评估清单。配对结果基于相同硬件后端 |
| [倍率校正回放](../architecture/cal/README.md) | [冻结 logits](https://github.com/ayumurephael/EXP_GW_SRSA_261218/tree/a597b8795198be56f45f5caa283da026ca97c5e0/results/logits) 和测评依赖。文件版本及指纹见 [archive.py](../architecture/cal/archive.py) |
| [根因前向](../rca/gpu/README.md) | 固定版本模型源码、匹配权重、已获授权的预处理观测和四份协议清单。从 `rca/` 启动，在独立工作目录生成结果 |
| [静态审计与探针](../rca/sync/audit.md) | 公开模型包、模型依赖及此前的派生归档。审计脚本接受环境变量，输出默认写入 `rca/sync/replay/` |

12 月 22 日的目录保持原始复现包的布局，部分脚本使用原实验主机上的绝对路径或依赖相邻实验。迁移时请在副本中改写路径。尤其要检查 [population.py](../architecture/population.py) 的 `M、S、F、G、E`、[align.py](../architecture/sg/align.py) 的 `release` 和 [census.py](../architecture/unit/census.py) 的数据根目录。离线校验不访问这些位置。重新运行模型时要分开保留原始档案和本次新结果。

## 源材料如何归档

| 来源 | 当前位置及处理 |
|---|---|
| `2026-12-22-mr-trace-diagnosis/MR-TRACE架构诊断.html` | [architecture/](../architecture/) 下的原件。解包得到的 131 个源文件均与原目录逐字节一致。保留了相对路径，报告中的 30 个本地文件链接可直接使用 |
| `MR-TRACE诊断实验与复现.zip` | [原始 ZIP](../archives/MR-TRACE诊断实验与复现.zip) 和[逐文件 SHA-256](../architecture/SHA256SUMS.txt)。图通道顺序未校正的早期输出没有用于诊断 |
| `2026-12-19-19k-rca-review/README.md` | [rca/README.md](../rca/README.md) 保留窗口和候选字段说明，并将命令拆为[结果复算](../rca/results/README.md)与[模型前向](../rca/gpu/README.md)两部分 |
| `2026-12-19-19k-rca-review/sync/audit.md` | [rca/sync/audit.md](../rca/sync/audit.md) 保留推导、表格、版本证据和实验建议。把本机路径改成固定版本引用，四项探针的 JSON 与原结果的字段和值一致 |
| 12 月 19 日的代码、报告与结果 | 采用[可移植复现版](https://github.com/ayumurephael/Exp_RCA_20261219/tree/fc0cbcd6716f8a59d09856701829fd54727b8ef9) 的源码布局，重新连接审计、报告和结果。18 份核心结果与原目录逐字节一致，见[校验表](../rca/results/SHA256SUMS) |

原始架构 ZIP 的 SHA-256 为 `9a340f338e78778ab74ca2ffe59d3ea96b2b8efc2eaa63bd5d7c08046ba37644`。公开 [19k 权重](https://huggingface.co/ayumurephael/MR-TRACE-19k) 的 SHA-256 为 `85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324`。原始训练快照的封装不同，校验值见[审计](../rca/sync/audit.md)。

完整的 `records.zip` 已包含早期 `init.zip` 的全部 1,207 份窗口数组。归档省去重复中间包、同步模型卡的脚本、远程登录工具和其他模型的迁移项目。档案只提供本次诊断所需的派生输出，不含受限数据的原始测量值、训练语料、权重或登录凭据。
