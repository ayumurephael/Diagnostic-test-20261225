# MR-TRACE 19k 诊断实验

本仓库归档同一组冻结权重的三次诊断。最新的 [197 组单路根因实验](rca-197/README.md) 可直接逐事件检索，逐窗张量及完整搜索输出单独[按需下载](rca-197/data/README.md)。

**[下载完整仓库](https://github.com/ayumurephael/Diagnostic-test-20261225/archive/refs/heads/main.zip)**　·　[实验与证据索引](docs/EVIDENCE.md)　·　[复核与来源](docs/REPRODUCTION.md)

解压后用浏览器打开下表中的 HTML。三份报告均可离线交互。请保留解压后的目录结构，以便从报告跳转至源码和逐项数据。

| 先看什么 | 报告 | 代码和结果 |
|---|---|---|
| 197 组单路干预如何改变首位命中和多根召回 | [rca-197/report.html](rca-197/report.html) | [按问题导航](rca-197/README.md) · [全表](rca-197/results/all_arms.csv) · [重现实验](rca-197/reproduction/README.md) |
| 路由矩阵代表什么，为什么换单位或倍率会改变得分 | [architecture/MR-TRACE架构诊断.html](architecture/MR-TRACE架构诊断.html) | [实验说明](architecture/README.md) · [原始复现包](archives/MR-TRACE诊断实验与复现.zip) |
| 真实根因在哪一轮掉队，哪些时间聚合会改变排名 | [rca/report.html](rca/report.html) | [根因实验](rca/README.md) · [架构审计](rca/sync/audit.md) · [结果字典](rca/results/README.md) |

## 从结论追溯实验

| 问题 | 冻结实验的观察 | 可核对的原始结果 |
|---|---|---|
| GW-SRSA 是否恢复了因果边 | 在 192 个合成测试世界中，直接边识别 AUC 为 S 0.495、G 0.511、π 0.498。三个平均值均接近随机水平 | [逐单元统计](architecture/sg/heads.csv) · [结构世界对照](architecture/sg/summary.json) |
| 多倍率差异从哪里开始 | 在恢复到原始长度之前，180 个文件中已有 77 个的正常段平均 logit 跨倍率极差超过 1 | [逐文件分解](architecture/population.csv) · [等长对照](architecture/fixed.csv) |
| 校正收益能否跨来源保持 | TSB-AD-M 冻结分数回放的平均 VUS-PR 从 48.7661% 升至 55.7915%。7.0254 个百分点的增量中，GHL 贡献了 6.1375 个百分点 | [按来源拆分](architecture/cal/source_contribution.csv) · [校正对照](architecture/cal/methods.csv) |
| 迭代越深排名越好吗 | 75 起直接目标事件中，从第 1 轮到第 3 轮，17 起前移、25 起后移、33 起不变 | [事件排名](rca/results/event_scores.csv) · [逐轮读出](rca/src/readout.py) |
| 单证据块下的通道竞争 | 当证据轴上只有一项有效时，归一化后的权重恒为 1。508 起单块事件的五种等价干预都复现了原始读出 | [数学推导](rca/sync/audit.md) · [受控验证](rca/sync/support.json) · [逐事件对照](rca/results/unit-support.json) |

根因定位给定了事件边界。MSDS 服务、SWaT、WADI.A2 的 75 起直接事件与 MSDS 的 577 起指标代理事件分别汇总。使用事发前历史的规则、仅用事件内数据的规则和参考伪窗负对照也分别解读。以上观察来自已有基准，尚需独立数据验证。

## 离线复核

在仓库根目录使用 Python 3.10 或更高版本。依赖安装完成后，以下检查无需联网、GPU、模型权重或原始传感器数据。

```bash
python -m pip install -r requirements.txt
python tools/verify.py
python tools/verify.py --rebuild --replay
```

上面的命令适用于最初两项研究。新增研究的验证和查询见 [197 组验证记录](rca-197/reproduction/VALIDATION.md)。第一条检查命令校验归档、数据覆盖、报告链接、时间池化和排名汇总。第二条还在临时目录重建两份报告，并从冻结分数复算根因排名。模型前向重跑另需对应权重、源码和数据，详见[复核与来源](docs/REPRODUCTION.md)。

本仓库沿用 [Apache-2.0](LICENSE)。外部数据、权重和第三方代码遵循各自的使用条款。
