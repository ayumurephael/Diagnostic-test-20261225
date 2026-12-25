# 计量单位与多倍率响应的配对干预

本目录复现 19k 冻结网络的离线诊断。没有更新模型参数、发布分数或使用标签选择推理方法。与主报告合并时使用 section.html，重绘仅需同目录 Python 及 NumPy、pandas。

## 实验记录

- census.csv 包含 180 文件 × 6 倍率。按文件内容哈希去重计算，再按 180 条原清单展开。dead 为恒零，constant 含所有常量，zero_var 是非恒定且 IQR=0 的组合。affected 为窗口里至少一个非恒定通道触发分母 1，floor 为连续下限区间内的通道窗数。down_changed 与 up_changed 为变换后分母不满足一次齐次性的组合数，未扣减裁剪相同的情况。
- paths.csv 含 20 个真实窗口和 24 个可控合成干预。合成窗口用 4 个随机种子生成，只用于验证稀疏切换、缩放、平移与常量的影响。它们没有因果图。每组按样本内所有点取细尺度检测 logit 变化的平均绝对值。各 token 与流的差异是 RMS。额外的 floor 与 small 组分别对同一连续通道乘 1/1024 与 1/2048，具体分支由逐窗 IQR 决定，不能直接按组名视作全部命中下限。
- paired_results.csv 包含 16 个指定文件，每个文件 6 种处理，相同 A100 后端配对。文件按来源和算量指定，不是全量性能估计。h100_pr 是原始发布值对照，不参与组间差值计算。ρ 为相对本机 base 的逐点 Spearman 相关。cases/*.csv 含恢复前后各外部倍率的 logit 统计。cross_scale.csv 为按文件、处理对六个倍率的均值与标准差分别取总体标准差。
- zoom.csv、zoom_d.csv、zoom.npz 分别记录 SMAP 166 单通道干预、按倍率统计和绘图数据。选例发生在查看配对分数后，仅作诊断。
- summary.json 和 section.html 直接由 report.py 读取上述结果生成。打开 section.html 时请使用 UTF-8，主报告提供公共样式。

## 重跑

原云端输出在 /data1/zhangchen/2026-12-22/mr-trace-diagnosis/unit。19k 的代码、权重、eva.json、expected.csv、Multi_MR-TRACE(ZS).csv 取自 /data1/zhangchen/2026-12-21/mr-trace-zs。原始数据目录为 /data1/zhangchen/2026-11-26/benchmarks/TSB-AD-M。各路径见 census.py，迁移时对应修改 ROOT、DATA 和环境路径。原运行使用 A100、PyTorch 2.2.1、BF16，paths.py 为 FP32。paired.py 对旧版 autocast 接口作兼容并使用 PyTorch 分支。它固定每张卡使用上限 12 GiB。为消除相同输入的重复计算，paired.py 只推理一次字节完全相同的归一张量。它改变了前向的分批方式，主报告列出与 H100 已发布结果的最大偏差。已有 cases/*.csv 的文件会跳过，要全新推理请复制五个计算脚本和 report.py 到新的空输出目录，并在该目录下执行。

```bash
export PYTHONPATH="$PWD:$HOME/.cache/mr-trace-zs-cpu-20261221:/data1/zhangchen/2026-12-21/mr-trace-zs:/data1/zhangchen/2026-11-26/vendor"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 census.py
python3 paths.py
python3 paired.py
python3 measure.py
python3 zoom.py
python3 report.py
```

measure.py 需要完整 cases/*.npz 与原始标签、周期。它可在 paired.py 启动后独立轮询新结果。zoom.py、measure.py 等均不修改原始代码。原始计算中的 GPU 编号仅用于标识具体复现条件，重跑时请按可用设备选择。

## 源文件 SHA-256

```text
85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324  MR-TRACE-19k.pt
a99e29d9105d351f285fafc3c5f38feb1bd349c2c20d80f669599cd1e41f362d  TSB_AD/models/_mr_trace.py
2a768d3ac51a4b2aaf127660366f87ba9224f5dafde1d79bb7a0388798de998e  TSB_AD/models/MR_TRACE.py
```
