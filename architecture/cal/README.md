# MR-TRACE 19k 跨倍率诊断

## 复验

Windows PowerShell。在本项目 `D:\桌面\AutoResearch` 下使用项目 Python。无需联网、GPU 或下载新模型。运行 `run.py` 需要原始 164 组冻结 logits。默认从 `runs/2026-12-18-gw19-publication/EXP_GW_SRSA_261218/results/logits` 读取，可传 `--logits` 改为等价目录。依赖见 `archive.py` 中固定 GitHub 版本和哈希。归档源为 [EXP_GW_SRSA_261218](https://github.com/ayumurephael/EXP_GW_SRSA_261218/tree/a597b8795198be56f45f5caa283da026ca97c5e0/results/logits)，使用其中六路原值输出。`spot.py` 还使用默认归档及 `runs/2026-12-21-mr-trace-zs/official/TSB_AD/evaluation/basic_metrics.py` 的原始官方积分代码。

```powershell
Set-Location 'D:/桌面/AutoResearch/runs/2026-12-22-mr-trace-diagnosis/cal'
$P='D:/桌面/AutoResearch/.venv/Scripts/python.exe'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& $P -B run.py --workers 4
& $P -B aggregate.py
& $P -B intervene.py
& $P -B spot.py
& $P -B render.py
```

- `plan.md` 在本轮回放前冻结。旧结果已知。`policy.py` 负责不使用标签、训练集长度、文件标识或来源的候选。`run.py` 只将六路 logits 和恢复后矩阵送入候选，标签用于计分和诊断。
- `per_file.csv` 逐文件原始比值。`methods.csv` 及 `by_source.csv` 的均值按百分数，差异按百分点。`methods.csv` 比较方向为该行方法减 self。`pre_gate`、`pre_moments` 分别只将触发或减扣统计放在原始网格上，输出端仍采用发布版 12d 恢复。`only_*` 使用单倍率恢复后的 logit，`native` 与 `only_1` 是相同对照。`drop_*` 固定全六路的强弱路由和尺度参数，去掉指定倍率后重新分配剩余权重。
- `tail.csv`、`streams.csv` 记录每个文件、倍率的尾概率检查和贡献分解。`tail_rates.csv`、`mass.csv` 的份额为百分数。`source_contribution.csv` 中 new 与 old 为原始比值，avg_pp 与 total_pp 为百分点。`file_gain.csv` 依次列出各文件的 self 与 base 及增量。
- `intervene.py` 为看到第一轮结果后的机制反证。`intervention_files.csv` 中未达标路平均规则在无剩余路时回退原始均值。强弱门固定，仅 up/down 重新计算路由。`interventions.csv` 是百分数。`render.py` 将探索反证纳入 `summary.json`，并生成可嵌入主报告的 `section.html`。
- `spot.csv` 包含原始官方 VUS 积分的抽检。每条原始归档解压时校验压缩文件和解压后指纹；两份事件表须一致。`replayed.csv` 为上一轮全 180 文件独立回放，非重新运行 GPU 的结果。`run.py` 逐文件检查 self 结果与该对照的误差小于 10⁻¹⁰。
- `source_bootstrap` 的逻辑在 `aggregate.py` 和 `render.py` 中。每组重抽 17 个来源，保留每个来源所含的全部文件，不将相同输入的复制文件视为独立来源。逐个删除来源重新计算固定方案的增量，并未在剩余来源搜索最佳配置。置信区间与双侧符号交换检验受同一基准已被观察过的限制。不能宣称获得了独立外部验证。