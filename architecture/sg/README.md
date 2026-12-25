# MR-TRACE(ZS) 19k · GW-SRSA 路由检查

## 阅读与复核

- section.html 是综合报告的离线片段。热图支持 4 个样本、384 个单元及其均值。选择格子可读出同一通道对的数值，展开后能检查 1× 第 1 层第 1 头第 1 槽的聚合前轨迹。
- summary.json 是图边识别、描述统计和整网干预结果。extra.json 是行列偏好及保留 G 非对角均值的结果。per_window.csv、heads.csv、profiles.csv、control.csv、extra.csv 分别提供逐窗、逐单元、逐层、控制对和附加诊断。heads.csv 的 scale 用实际倍率。summary.json 的 probe.index 按 [尺度顺序, 层, 头, 槽]，四个量均从 1 开始，尺度顺序 1、2、3 对应 1×、8×、32×。
- matrices.json 中 S、G、pi 数组的第 0 张为平均值，之后按尺度、层、头、槽的顺序展开，槽的变化最快。热图值用万分之一为单位存储。patch 仅保存首单元的同位置单位化内积。导出图 lag 采用行接收、列供给，正整数是滞后，零表示无边或自环已屏蔽。
- 最终统计只读取按导出顺序对齐的结构图。preliminary-unaligned 目录是生成器通道顺序审计之前的原始排查记录，图指标无效，请勿用于分析。中央发布数据、权重和原始前向记录从未改写。云端最终图统计在 sg/ aligned 子目录。

## 版本与环境

MR-TRACE 的模型快照来自 Multi-resolution-TRACE 的 Gain-Weighted-Anti-Redundancy-SRSA 分支，提交 556e27debad99c552b36abae6d092ef274215bec。sgmodel.tar.gz 为该提交的 shifted_attention 目录。Data-Generator 的 sster_data/scm.py 版本为 3b31e5a33301e04f8606b601302814d08711d55e。19k 权重 SHA-256 为 85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324。运行使用单张 H100 PCIe，PyTorch 2.10.0+cu128，BF16 autocast，路由归约采用 FP32，关闭 TF32。模型处于 eval 模式，无梯度。probe.py 检查权重 SHA、发行声明及选中的真实时序源文件哈希。

## 从头重算

云端工作目录 /data1/zhangchen/2026-12-22/mr-trace-diagnosis/sg 。在新目录中复制 .py 和 .json 输入与 sgmodel.tar.gz，权重、数据位置见 probe.py 和 align.py 的绝对路径。无需重新训练。使用空 records 目录从头前向，或链接到既有只读 records 跳过 probe.py。后者不可直接使用原始记录中的物理图。analyze.py 与 extra.py 自动调用 align.py，在内存中将物理图对齐到导出通道。

    tar -xzf sgmodel.tar.gz
    export PYTHONPATH=$PWD:/data1/zhangchen/2026-11-26/vendor
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python3 -B probe.py
    python3 -B analyze.py
    python3 -B extra.py
    python3 -B mass_probe.py
    python3 -B diagnostics.py

## 取样与解释边界

1. 对正式 train 和 test 均打乱 n008 清单，种子 317。逐个收集每个机制下不同祖先的首个 T=1024 完整、等间隔、具有非自环边的窗口。每类机制分别取 24 和 48 个，共 96、192 个结构世界。8 通道结构图由发行版生成器的世界种子重建。build/order-8.npy 必须与每个 private 分片回放的 physical_to_exported 逆映射一致。训练发行版中的样本不保证曾在前 19000 步中被采到。
2. 真实文件按 eva.json 顺序，在 6–26 个通道、至少 2048 点的范围内，每来源最多 3 份不同哈希。每份文件取开头以及首次阳性前 512 点开始、裁至可行起点的两个窗口，用原始推理的 normalize_window。选窗用标签，模型输入不含标签。只解释原倍率窗口，不是官方整榜打分。
3. 控制组的噪声和因果传播见 probe.control。使用周期边界，延迟传播是受控对照，未将首尾视作物理因果事件。
4. 置信区间按窗口所属独立结构世界或真实文件等权自助采样 3000 次，随机种子 621。替换 G 为 I 的整网干预在全部真实窗及前 16 个 test 世界上进行，真实文件先对两个窗口平均。按单元重算 π 的分析覆盖全部窗口。
5. 诊断探针未更新模型。AUC 衡量通道对是否为生成器直接边，不能与异常检测、根因排名的 AUC 或命中率等同。
