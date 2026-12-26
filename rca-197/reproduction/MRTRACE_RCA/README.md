# MR-TRACE 19k 单路根因定位

[完整复现步骤](../README.md) · [197 组干预](docs/EXPERIMENTS.md) · [读出公式与算例](docs/READOUT.md) · [权重来源与摘要](weights/README.md) · [验证记录](../VALIDATION.md)

从本目录运行以下命令即可检查代码、复用仓库中的历史结果并验证计分。使用 Python 3.12，保留断言。

```bash
python -m pip install -r requirements.txt
python run.py check
python prepare.py
python run.py test
python run.py agent --dry-run --jobs all --grid pilot
```

完整张量包的下载、核验与查询工具在 [data](../../data/README.md)。`app/simple_rca.py` 提供单事件接口。请先核对事件时间边界及候选列顺序。`run.py` 在 `local/` 或指定的 `--out` 写入计算结果，初次补采请使用全新目录。
