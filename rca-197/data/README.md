# 197 组 MR-TRACE 19k 根因定位实验数据

[下载 Release `rca-197-19k-v1`](https://github.com/ayumurephael/Diagnostic-test-20261225/releases/tag/rca-197-19k-v1) · [文件清单与 SHA-256](manifest.json) · [查询与解包工具](rca_data.py) · [指标校验](audit_scores.py)

共 197 个模型干预或输入设置，以下称为实验臂。各臂均覆盖 75 个直接目标事件。包中含完整逐窗、逐通道、逐 patch 的模型输出与各读出规则的逐事件结果，未收录模型权重和原始观测。CPU 可复查排名、重新计算通道分数和验证统计表。重新进行模型前向还需单独准备权重及相应数据权限。

## 快速查询

以下命令从仓库的 `rca-197/` 目录执行。建议 Python 3.11 或更新版本。`list`、`unpack` 和 `verify` 只依赖标准库。查询和复算需要 NumPy，读取元数据和复算读出需安装 [复现工程](../reproduction/MRTRACE_RCA/) 的 CPU 依赖。先查看需要哪些包，再按需下载。

```bash
python data/rca_data.py list --group pilot --arm polarity
python reproduction/MRTRACE_RCA/prepare.py
python data/rca_data.py query --download --group pilot --arm polarity --event 0-000 --readout 4x8/lse4/max/ema60
```

准备命令从仓库内已有归档核验并放置事件元数据，不需下载权重。示例只下载 pilot 包（9,194,876 字节）。首个事件为 MSDS 的 `image-iteration-250`，目标 `openstack.glance` 排第 3，MRR 33.33%、Hit@1 0%、Recall@3 100%。不准备元数据仍可查询数值及从零开始的候选索引。省略 `--readout` 时取该臂当前网格的第一行，与性能无关。

查看全部候选的未归一化得分时加 `--vectors`。工具按需再读对应 cache 分包，从时间块分数重算选定读出，核对前三名、首个真目标排名、并列数量、随机破并列期望命中率及三项指标。查询过程无需写入 `local/`，每次只解码选中实验臂对应的数据流。

```bash
python data/rca_data.py query --download --group pilot --arm polarity --event 0-000 --readout 4x8/lse4/max/ema60 --vectors
python data/rca_data.py query --download --group cache --arm base --event 1-000
```

## 解包和复核

只恢复一臂时可以同时指定多个分组。需要横跨实验臂的汇总表时，完整解包该分组。

```bash
python data/rca_data.py unpack --download --group pilot --group cache --arm polarity --output reproduction/MRTRACE_RCA/local
python data/rca_data.py verify --group pilot --group cache --arm polarity --source reproduction/MRTRACE_RCA/local
```

完整恢复约需 845 MB 的归档与输出空间，建议预留 1.2 GB。工具遇到已存在且内容相同的文件会跳过，遇到不同内容会停止。可以重新执行补齐，或更换 `--output`。手动下载时，将 10 个 ZIP 放在 `data/packs/`，也可以通过 `--packs DIRECTORY` 指定本地目录。省略 `--download` 时全程离线。

```bash
python data/rca_data.py unpack --download --output reproduction/MRTRACE_RCA/local
python data/rca_data.py verify --source reproduction/MRTRACE_RCA/local
python reproduction/MRTRACE_RCA/prepare.py
python data/audit_scores.py reproduction/MRTRACE_RCA/local
```

`verify` 校验各 ZIP 字节数、SHA-256 和归档内逐臂文件树摘要。附加 `--source` 后，还会逐字节比对该目录。`audit_scores.py` 从事件表读取真目标集合，通过已保存的排名和前三位候选检查各指标与每个 `grid.csv` 的来源均值和宏均值。该步骤不执行模型前向，目标排名大于 3 时只能从前三位确认其未进入前三。验证完整候选排名应从对应 `block` 重算，见上方 `--vectors`。

## 数据组织与口径

|分组|实验臂|读出行数|事件 × 读出|解包文件数|解包字节|下载字节|
|---|---:|---:|---:|---:|---:|---:|
|cache|197|—|—|14,776|228,297,939|197,746,416|
|pilot|197|13,968|1,047,600|1,004|58,521,803|9,194,876|
|locked|4|296|22,200|29|912,877|175,472|
|wide|4|21,120|1,584,000|29|20,209,012|4,879,616|
|deep|4|303,104|22,732,800|35|274,258,915|51,089,850|
|合计|197 个不同臂|338,488|25,386,600|15,873|582,200,546|263,086,230|

- 每个分组都重复使用同一批 75 个事件。MSDS 直接注入服务对应 `0-000` 至 `0-028`，SWaT 直接目标对应 `1-000` 至 `1-034`，WADI.A2 对应 `2-000` 至 `2-010`。不同网格存在相同读出，表中行数按保存的记录计数。多次比较的探索结果不能等同独立测试。
- `local/cache/<arm>/<event>.npz` 保存 `block[窗口,4,通道,patch]`。第 0 项为初始读出，第 1 至 3 项为迭代读出，复算使用 `block[:,1:4]`。`bounds` 为各窗口的左闭右开索引，`anchor` 为定位锚点，读出时以 `anchor - bounds[0,0]` 为首窗相对位置。`native` 为逐窗原生通道 logit，`r1`、`r2` 为前两轮沿 patch 的 log-mean-exp 汇总。`recipe` 记录干预参数，`signature` 对应原始 `runtime.json` 摘要，`sha` 为训练权重指纹。`drift=-1` 表示无配对参照。
- `local/scores/<group>/<arm>/events.npz` 中，`keys` 记录规则标识，`events` 给出事件顺序。`scores[事件,读出,3]` 最后一维依次为 MRR、Hit@1、Recall@3，单位均为百分数。`top` 是前三名的从零开始通道索引，`rank` 为从 1 起的首个真目标排名。`ties` 是与首位同分的候选数，`expected_hit_random_tie` 为均匀随机破首位并列时的期望命中率，单位为百分数。固定排名按通道的稳定哈希破并列。
- `grid.csv` 按来源先平均事件，再等权平均三个来源。MRR 由首个真目标排名的倒数得到，Recall@3 的分母是实际真目标数。`examples.csv` 仅保存部分例子，完整输出在 `events.npz`。`intervals.csv`、`holdout.csv`、`paired/`、`combined-*.csv`、`drift-*.csv` 原样保留。四臂分组包含 `pair`、`pair_noATF`、`polarity`、`polarity_noATF`。

## 封装与校验细节

每个 ZIP 含多个独立的 `<group>/<arm>.tar.xz`，分组共用的 CSV 位于 `_tables.tar.xz`。五个 `runtime.json` 的原始字节在清单中以 Base64 保存，便于仅恢复一臂时也能核对签名。所有 NPZ 直接保存原字节，无量化和重新编码。每个臂按相对路径排序，逐文件拼接 UTF-8 编码的「路径、空字节、十进制长度、空字节、内容 SHA-256 十六进制、换行」并计算 SHA-256，写入清单的 `tree` 字段。解包只接受既定目录内的普通文件。

维护者可执行 `python data/pack_rca.py reproduction/MRTRACE_RCA/local --out NEW_FOLDER` 重建归档。输入需要是这次完整的本地目录，输出请选择空目录。不同 Python、liblzma 版本生成的压缩字节可能不同，解包文件应一致。
