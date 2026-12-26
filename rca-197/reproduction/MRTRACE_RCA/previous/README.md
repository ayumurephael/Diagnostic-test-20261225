# 上一轮单路读出的回放

`replay.py` 覆盖最终 4,674 项历史配置。中间的 1,686、3,051、4,671 项扫描已被最终网格覆盖。`runs/events.npz` 保留当时的逐事件数组，计分范围为 0 到 1。新一轮 `app/experiment.py` 使用 0 到 100 的百分制。`verify.py` 独立核对七项重点规则，`tables.py` 负责汇总和留出诊断，`single_pass.py` 保留当时模型钩子和读出。`audit.py` 对全部存档数组逐字段比较，严格模式遇到差异即报错。

从 `MRTRACE_RCA` 运行 `python run.py prior`。若需要区分浮点近并列，使用 `python run.py prior --audit-ties`，详见[实测记录](../../VALIDATION.md)。两种模式都保留原存档和复算后的精确名次。

本次额外采集了绕过 ATF 的逐窗张量。解包三个对应分支的缓存后，从 `MRTRACE_RCA` 运行以下命令复算扩展表。

```bash
python run.py export
python previous/replay.py archive --out local/extended --extended local/extra
python previous/tables.py local/extended
```
