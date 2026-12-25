# 实验与证据索引

[返回首页](../README.md)　·　[复核与来源](REPRODUCTION.md)

## 12 月 22 日 · 异常检测与骨干网络

在[架构诊断报告](../architecture/MR-TRACE架构诊断.html)中先选择文件或路由热图，再沿下表核对数据。从多个文件汇总时，保留评测清单的 180 个条目。研究重复输入时，按内容哈希区分 164 份不同序列。

| 研究问题 | 实验代码 | 结果与读法 |
|---|---|---|
| 亲和矩阵 S、键冗余 G 和供体权重 π 分别保留了什么 | [抓取前向](../architecture/sg/probe.py) · [通道对齐](../architecture/sg/align.py) · [结构统计](../architecture/sg/analyze.py) | [交互矩阵](../architecture/sg/matrices.json)含四个样本。每个字段的第 0 项为平均，此后为 3 尺度 × 8 层 × 8 头 × 2 槽。行接收、列供给。先对齐物理通道和导出通道，再比较有向边 |
| 去掉冗余惩罚后，供体构成和总质量怎样变化 | [质量匹配探针](../architecture/sg/mass_probe.py) · [干预](../architecture/sg/extra.py) | [质量分解](../architecture/sg/mass_probe.csv) · [逐窗统计](../architecture/sg/per_window.csv) · [对照组](../architecture/sg/control.csv)。单个头槽与整体均值分开看 |
| 改变计量单位时，哪一步破坏比例关系 | [普查](../architecture/unit/census.py) · [路径替换](../architecture/unit/paths.py) · [配对前向](../architecture/unit/paired.py) | [全量普查](../architecture/unit/census.csv)涵盖 180 个文件。另有 [16 文件配对](../architecture/unit/paired_results.csv)、[路径对照](../architecture/unit/paths.csv)和 [SMAP 单通道分析](../architecture/unit/zoom.csv)。子样本均值不能当作榜单指标 |
| 尺度差异源于平滑、重新标准化，还是时间压缩 | [恢复前后](../architecture/population.py) · [逐步干预](../architecture/intervene.py) · [等长对照](../architecture/equal_length.py) | [310 个配对](../architecture/pairs.csv)和 [108 个等长对照](../architecture/fixed.csv)。逐点绝对差的均值与两窗均值之差的绝对值衡量不同现象 |
| 哪些来源对校正结果影响大 | [事前方案](../architecture/cal/plan.md) · [候选规则](../architecture/cal/policy.py) · [后续干预](../architecture/cal/intervene.py) | [六路贡献](../architecture/cal/streams.csv) · [逐文件结果](../architecture/cal/per_file.csv) · [分来源统计](../architecture/cal/by_source.csv) · [干预结果](../architecture/cal/interventions.csv)。48 个初始列和 14 个干预列包含相同对照 |
| 合成验证集上拟合的关系能否迁移 | [逐倍率拟合](../architecture/transfer.py) · [联合回归](../architecture/joint.py) · [真实数据迁移](../architecture/transfer_tsb.py) | [验证祖先](../architecture/validation_ids.csv)和[测试祖先](../architecture/test_ids.csv)分开。[合成结果](../architecture/transfer.csv)关注 AP、NLL、Brier，[逐文件迁移](../architecture/affine_transfer.csv)看 VUS-PR |

子实验的字段、设备和取样说明分别在 [sg](../architecture/sg/README.md)、[unit](../architecture/unit/README.md) 和 [cal](../architecture/cal/README.md)。部分真实窗口根据标签定位以供解释。图边识别 AUC 的正例是合成世界中的直接边，不能据此认定模型输出了可识别的因果图。

## 12 月 19 日 · 根因定位与读出

从[根因报告](../rca/report.html)中的事件选择器进入。先保持事件、窗口和候选顺序固定，切换初始化和 1、2、3 轮，再比较读出方式。候选实体的顺序取自 [records.zip](../rca/results/records.zip) 中的 `meta.json`。交互图册为展示而舍入，数值复核使用 [候选向量](../rca/results/candidates.npz)。

| 问题 | 对照及入口 | 证据 |
|---|---|---|
| GRU 的轮次是否有益 | [模型探针](../rca/gpu/probe.py)读取四个状态。[提前退出](../rca/gpu/verify_depth.py)独立核对第 1 轮和第 3 轮 | [24 次早退复核](../rca/results/depth_check.json) · [完整逐事件结果](../rca/results/full_events.json)。冻结截断无法代替按不同深度重新训练 |
| 时间聚合是否稀释证据 | [历史矩阵实验](../rca/pooling/README.md)比较同一末轮二维矩阵的多种读出。[逐轮扫描](../rca/src/readout.py)再切换迭代深度 | [各规则结果](../rca/pooling/metrics.csv) · [逐候选名次](../rca/pooling/channel_ranks.csv) · [配对差值](../rca/pooling/paired_deltas.csv) |
| 单证据块时哪些导数消失 | [静态推导](../rca/sync/audit.md)与[受控梯度探针](../rca/sync/check_support.py) | [梯度输出](../rca/sync/support.json) · [短事件分层](../rca/sync/case_stats.json)。竞争路径退化后，特征门和残差仍可区分通道 |
| ATF 和关系流何时改变名次 | [机制重放](../rca/gpu/mechanism.py) · [读出组合](../rca/src/evaluate.py) | [门控与供体诊断](../rca/results/mechanisms.json) · [方法汇总](../rca/results/metrics.csv)。MSDS 代理面板要和参考伪窗一起检查 |
| 参考期、边界偏差和前文长度有何影响 | [边界平移](../rca/gpu/stress.py) · [负对照](../rca/gpu/calibrate.py) · [附加汇总](../rca/src/extra.py) | [压力归档](../rca/results/stress.zip) · [压力结果](../rca/results/stress.csv) · [逐事件分数](../rca/results/stress_scores.npz) |
| 路由能否拒绝无关通道 | [阈值与正交构造](../rca/sync/check_routing.py) · [独立噪声](../rca/sync/check_noise.py) | [路由参数](../rca/sync/routing.json) · [噪声响应](../rca/sync/noise.json)。与 12 月 22 日的图对齐和受控干预配合阅读 |

直接目标的原生三轮宏 MRR 为 35.49%。固定第一轮读出为 38.00%，第一轮加事件内多时长扫描为 40.99%。使用历史观测的四路融合达到 59.38%。最后一项增加了输入信息，不能把全部增益归给迭代深度。详见[完整方法键和协议](../rca/results/README.md)。
