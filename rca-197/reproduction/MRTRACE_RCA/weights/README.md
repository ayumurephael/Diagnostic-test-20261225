# 公开权重

[MR-TRACE-19k.pt](https://huggingface.co/ayumurephael/MR-TRACE-19k/resolve/cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8/MR-TRACE-19k.pt) · [固定版本](https://huggingface.co/ayumurephael/MR-TRACE-19k/tree/cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8) · [许可](LICENSE)

公开张量导出含根因定位头，计 132,763,598 字节。文件 SHA-256 为 `85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324`。事件包内 `sha` 字段 `6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9` 标识原始训练快照。公开导出和原始训练快照的封装不同。采集使用的实际文件摘要见 `local/cache/runtime.json` 的 `weight`。

仅复核已发布的张量和事件表时，无需本文件。在 `MRTRACE_RCA` 目录运行 `python prepare.py --weights` 可同时准备事件元数据和权重，SHA-256 校验通过后才会写入权重目录。已有公开权重时，可通过 `MR_TRACE_WEIGHTS` 环境变量或 `run.py --weights` 指定路径。仓库未重复托管模型文件。
