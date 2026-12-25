# 冻结 19k 的 GPU 重放

此模块用于从授权观测重新生成窗口和机制实验。仓库中的已归档分数可直接离线复算，复核指标无需重跑本模块。脚本不下载数据、权重或代码，不包含登录信息。原始训练快照和公开权重是同一训练结果的不同封装。

## 输入

1. 在 Linux 上准备模型仓库 [Multi-resolution-TRACE 固定提交](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/72e0d4cf4f1eb9121a50fea46529e33a5986919f)，使用其支持的 CUDA 版 PyTorch、Triton 及 NumPy、SciPy、scikit-learn。原实验使用 H100，关闭 TF32，BF16 乘法及 FP32 状态。不要使用 Python 的 `-O`。
2. 本地放置 [MR-TRACE-19k.pt](https://huggingface.co/ayumurephael/MR-TRACE-19k/resolve/cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8/MR-TRACE-19k.pt) 或原始 19k 快照。`params.py` 校验两种 SHA-256。输出内的 `sha` 表示原始训练快照标识，实际加载包的散列另记于 `input.json`。
3. 提供本地已授权并按原评测预处理的数据。`RCA_DATA/protocols/real/{panel}.json` 应为只含一条记录的 JSON 数组，记录有 `file`、`sha256`、`columns`。`RCA_DATA/data/benchmarks/{file}` 为 NPZ，含 `x[T,N]`、`time[T]`、`reference[R,N]`、`columns[N]`。无参考时 R=0。四份清单的固定 SHA-256 位于 `params.py`。本库不再分发原始测量值或受限清单，缺少授权输入时请用仓库已有输出复算。面板顺序为 MSDS 服务 29、SWaT 35、WADI.A2 11、MSDS 指标代理 577。事件范围使用 `results/records.zip` 中的 `meta.json`，起止为半开行索引。历史得分只在原生预测后核验，目标列不进入推理。
4. 在仓库外准备一个新目录作为工作区。单卡可用 GPU_IDS=0，多卡用逗号分隔设备序号。PYTHON 可选，默认为 python3。运行前确认每卡有足够可用显存，单个进程的分配器上限随阶段约 7–11 GiB，CUDA 上下文另计。

```bash
export MR_TRACE_CODE=/path/to/Multi-resolution-TRACE
export MR_TRACE_WEIGHTS=/path/to/MR-TRACE-19k.pt
export RCA_DATA=/path/to/authorized-panels
export RCA_REPLAY_DIR=/path/to/new-replay-dir
export GPU_IDS=0,1
bash gpu/launch.sh
```

入口按阶段等待工作进程，出错可在 `logs/` 查阅各卡记录。所有工作进程共享输出目录，使用 Linux 文件锁与原子写入。仅在输入和脚本不变的情况下原目录续跑。设置 `RCA_DIRECT_FIRST=1` 可按旧版优先策略先调度直接目标，算法相同。

## 阶段和产物

- `params.py` 校验输入并调用 `src/history.py`，生成历史对照 `history.json`。
- `probe.py` 采集 0、1、2、3 轮矩阵及通道竞争、门控、时间、路由和读出消融。共 1,754 份事件视图。原生概率与档案差值须小于 10⁻⁶。
- `mechanism.py` 独立重放 75 起直接目标的对称窗及事件头段，共 150 份。记录证据质量、供体变化、跨尺度门和上下文余弦，分离三轮 ACER 与三步 MM。
- `archive.py` 和 `methods.py` 生成 `records.zip`。`verify_depth.py` 对每面板首、中、尾事件的 1 轮与 3 轮执行逐候选检验，结果在 `depth_check.json`。
- `stress.py` 测量边界偏移与最短前文。`calibrate.py` 测量历史参考负对照，`bundle.py` 生成 `stress.zip`。每项 652 个文件。
- 输出均留在外部工作目录。仅在独立复算副本中替换四个同名输入，保留发布包原件。ZIP 时间戳、并发写入顺序与不同硬件的浮点差异可能影响文件摘要，应同时检查事件覆盖、原生预测误差、轮次读出及宏平均。发布包的校验摘要只适用于原档。
