# MR-TRACE(ZS) 19k 架构诊断

从 [MR-TRACE架构诊断.html](MR-TRACE架构诊断.html) 打开。图表和浏览数据均嵌入单个 HTML，离线可用。其余文件用于复现。没有更新主干或线上配置。没有用 TSB 的标签拟合校正或分配方法，既有基准已经多次查看，新增对照属于事后诊断。

## 如何复核

在本目录下用项目解释器执行以下命令。只重建网页需要已有 CSV、JSON 和各组 section.html，无需重新做推理。

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$P = "D:/桌面/AutoResearch/.venv/Scripts/python.exe"
& $P -B build.py
```

- [sg/README.md](sg/README.md) 解释亲和、键 Gram、读取权重、世界重建、导出通道置换和独立探针。必须先用 align.py 对齐后再计算图指标。图的行接收、列供给。不要把 384 头槽平均值与单个单元混淆。
- [unit/README.md](unit/README.md) 列出 180 文件普查、16 文件压力测试、20 窗路径替换和 SMAP 单通道对照。逐通道单位变换不是提分规则。
- [cal/README.md](cal/README.md) 给出分数存档、官方指标核对与校正对照。48 个首轮列和 14 个干预列包括重复基准，不代表 62 个独立方法。

## 复测顺序与数据依赖

GPU 实验目录为 `/data1/zhangchen/2026-12-22/mr-trace-diagnosis/core`。本次额外前向使用 2227 节点、PyTorch 2.2.1、FP32，禁用 TF32 并走非 Triton 参考实现。路由抓取另见 sg 组记录。环境要求 NumPy、pandas、SciPy、torch。网页生成还需要 beautifulsoup4。下列为云端 Linux 命令，在上述目录使用。可设置 EVAL_ROOT、TSB_DATA、RELEASE 更换数据位置。单独的测试路径不会写入原始数据目录。

```bash
export PYTHONPATH=/data1/zhangchen/2026-11-26/vendor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export EVAL_ROOT=/data1/zhangchen/2026-12-21/mr-trace-zs
export TSB_DATA=/data1/zhangchen/2026-11-26/benchmarks/TSB-AD-M
export RELEASE=/data1/zhangchen/2026-12-04/release-2016k-data-generator
python3 intervene.py full
python3 equal_length.py
python3 transfer.py
python3 joint.py
```

1. EVAL_ROOT 提供 TSB_AD/models/_mr_trace.py、MR-TRACE-19k.pt 与 eva.json（含 file、n、channels、source_sha）。模型提交 556e27debad99c552b36abae6d092ef274215bec，检测提交 2f1dde402ded4b2e8ca77703b7bd53e97c9bf102。权重 SHA256 为 85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324。模型只推理不更新。复现时每次版本使用独立工作目录，pairs 文件夹和 validation.npz、test.npz 是中断续跑缓存。
2. intervene.py 按 eva 清单校验原始文件哈希，去重后生成 pairs.csv。取首四条检测输出验证手工拆分与官方模型 forward 的一致性。等覆盖实验不做 12d 恢复。AB_abs 等为逐点绝对差的时间均值，z_absmean 为两个时间均值之差的绝对值。equal_length.py 使用 pairs.csv 选择同格数实验，生成 fixed.csv。gap 是两个窗口均值的绝对差，drift 是相对原模型的逐点平均绝对扰动，sd 是两窗的时间标准差均值。
3. transfer.py 检查 3b31e5a33301e04f8606b601302814d08711d55e 发行版。按种子 1761 从 validation 和 test 独立选结构世界，各 192 个，见 validation_ids.csv、test_ids.csv。prefix 和 same1 代表同一原始合成输入。full 表示对已经标准化和裁剪的公开输入再做分块均值与窗口标准化。same 只做块均值。nostat 在 full 上置零八项显式统计。transfer.csv 的 delta 固定指未校正相对 prefix 的差值。每套六路各拟合 12 个参数，主迁移只取 full。joint.py 分别对按块复制和 12d 最大值两种恢复拟合非负联合逻辑回归，不需要 GPU。两种实验只在合成验证集上拟合，未使用真实数据标签优化权重。
4. 将 pairs.csv、fixed.csv、transfer.csv、affine.json、joint.json、validation_ids.csv、test_ids.csv 取回当前目录。在上述 Windows 项目解释器中运行 population.py、transfer_tsb.py、build.py。依赖既有相邻实验目录的 19k 原生分数、标注、周期和参考表，绝对路径和环境变量见 population.py 开头。两份独立事件记录必须逐项一致。归档 164 个内容哈希按评测清单展开为 180 条，逐文件校正回放与 expected.csv 误差要求低于 1e-10。affine_transfer.csv 的 joint 和 jointMax 直接使用拟合的融合 logit。NLL 和 Brier 均使用各路对应的 Sigmoid 概率。
5. 输出快照含实验源码与统计，不含受限基准原始文件、完整训练数据和权重。云端原始前向数据单独保留。上次未对齐的排查存档不用于结论。
