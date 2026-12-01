# Reproducibility

| 目标 | 输入 | 结果 |
| --- | --- | --- |
| Public Result Verification | 公开的逐题数值、样本顺序和冻结统计协议 | 重建汇总、分跳结果、重复试验比较与配对区间。 |
| Benchmark Evaluation | 固定开发集、先前样本清单、候选索引、上游代码、编码器和模型服务 | 产生一次新评测的回答、轨迹、用量和分数。 |
| Historical Trace Replay | 原始任务清单与索引、对应运行的历史请求、响应和工具日志 | 复查历史输入下的请求构造、工具结果和终止行为。 |

以下模块命令均在仓库根目录执行。纯统计复核可独立运行。完整应用与原始研究环境使用 Python 3.12、macOS ARM64 及 POSIX 文件锁。平台和数值库版本会影响可用 wheel 和向量索引的字节表示。[环境锁](../environment.lock) · [实验协议](../configs/benchmark-protocol.json)

## Public Result Verification

使用 Python 3.12 和 NumPy 可逐值复核已发布汇总。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5
python -m benchmarks.evaluation.verify_public
```

程序读取四组各 102 条主实验记录以及两个策略各 12 条复跑记录，核对题号与样本顺序，并依据冻结种子和各层大小重新抽样。比较覆盖各组汇总、分跳结果、两两差值及 95% CI、复跑前后的题级变化。短答用各题内部的等价类表示，保留同一题答案是否变化的信息。已经得到的 EM、F1、Support F1 是复核的输入。重新从原始回答评分需要下述 Benchmark Evaluation 的输入。[数值记录](../results/benchmark/scored-items.json) · [参照汇总](../results/benchmark/summary.json) · [复核入口](../benchmarks/evaluation/verify_public.py)

统计表可从公开汇总直接重建。五张 SVG 的生成还需要 Matplotlib 和 NumPy，图表使用公开汇总与案例标签。绘图会写入 `figures/`，相同数值在不同字体和库版本下可能产生不同 SVG 字节。可在单独的检出目录运行，以保留原始图件。

```sh
python -m benchmarks.evaluation.tables
python -m benchmarks.evaluation.figures
```

## Pinned Runtime and Document Corpus

`scripts/bootstrap.py` 获取固定上游 A-RAG 提交 `a44de6b2216bf6791979c4b6ac4ae106212fa1a6`、固定版本 MiniLM 的本地文件和 tiktoken 资源，校验编码器权重及分词器的 SHA-256。按下列顺序安装可使 Python 包和运行时读取的上游提示来自同一 checkout。`requirements.lock` 是原实验冻结清单覆盖的依赖文件。[资源获取脚本](../scripts/bootstrap.py) · [固定版本与第三方许可](../THIRD_PARTY.md)

```sh
python scripts/bootstrap.py
python -m pip install -r environment.lock
python -m pip install --no-deps ./upstream/arag
python -m pip check
python -m unittest discover -s tests -v
```

工程测试注入编码器和模型响应，在临时数据库中检查工具调用、来源摘录、请求超时、预算和状态恢复，无需密钥。应用使用本地 MiniLM 和 SQLite，默认 DB 为 `.runtime/application/agent.sqlite`，可通过 `TRACEABLE_RAG_DB` 指定位置。创建本地 `.env` 并填写 `DEEPSEEK_API_KEY`，或设置同名环境变量，然后在本地启动服务。

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

另开终端，从官方来源下载四篇论文和一份技术文档，按清单核对文件哈希后，通过 HTTP 导入运行中的应用。

```sh
python scripts/bootstrap.py --corpus
python -m benchmarks.application.seed
```

也可以从单个 Markdown、TXT 或文本型 PDF 开始。在线问答会把问题、用于消解指代的历史及选中的原文发送至 DeepSeek，并产生费用。Run 和 Trace 保存于本地数据库。[文档上传、问答与引用查询示例](../README.md#local-document-qa) · [语料清单](../configs/corpus-manifest.json)

## Historical Fingerprints

原始公开提交为 `df77b4d50cdc8f94d15b52d8a5ce69514d1abd4f`。两份历史冻结清单保留实验时使用的相对路径、源码指纹与上游版本。迁移映射记录旧路径、原始文件 SHA-256 和现路径。纯移动条目沿用原 SHA-256，修改条目另列现版本指纹。更改导入、资源位置或统计入口的文件可对照历史提交查看差异。模型权重作为单独获取的资源核验。[策略冻结清单](../configs/strategy-freeze.json) · [评测冻结清单](../configs/benchmark-freeze.json) · [路径及指纹映射](../configs/source-migration.json) · [校验程序](../src/provenance.py)

```sh
python -m src.provenance
python -m src.provenance --check-history
python -m src.provenance --include-model
```

历史核验需本地 Git 含原始提交对象，浅克隆可先获取相应历史。最后一条命令还需已下载的 MiniLM 权重。迁移后的源码校验记录其当前字节，原实验的可追溯依据仍是历史清单和历史提交。

## Benchmark Evaluation

### Rebuild the Candidate Pools

正式数据构建需要先前样本的排除信息。输入包括固定的 MuSiQue-Ans v1.0 dev JSONL、A-RAG 公开的基准问题清单，以及 5 题、40 题、40 题三批历史问题的 ID 和题面。最终样本清单记录留出题目、重复试验子集、任务和标签哈希等，但未包含三批排除清单的全部内容。固定数据源和抽样代码可重建这些输入。以下顺序假定已完成上游和编码器安装，使用单独的工作副本和足够的本地空间。[样本选择](../configs/benchmark-selection.json) · [构建脚本](../benchmarks/evaluation/sample.py)

| 顺序 | 命令 | 后续抽样依赖的产物 |
| --- | --- | --- |
| 1 | `python scripts/prepare.py` | 固定开发集的前缀、上游题单 `data/benchmark-questions.json`、5 题清单 `data/questions.json`。 |
| 2 | `python -m benchmarks.baselines.prepare_dev` | 完整开发集 `data/baselines/dev.jsonl`、其哈希、40 题清单 `data/baselines/tasks.json` 及候选池。 |
| 3 | `python -m benchmarks.strategies.sample` | 在排除前 45 题及其组件后得到另 40 题，写入 `data/strategies/tasks.json` 等文件。 |
| 4 | `python -m benchmarks.evaluation.sample` | 排除合计 85 题与重复组件，生成 `data/evaluation/` 中的任务、标签、各题索引和 manifest。 |

核对 `data/evaluation/manifest.json` 中的 `qids`、`repeat`、各层候选数、`tasks_sha256`、`labels_sha256` 与公开清单。最后两项是有序任务文件和标签文件的字节指纹。句向量索引还依赖模型文件、分句实现和数值库。通过两个公开源文件和冻结抽样逻辑复查，85 个先前排除项、正式集 102 个有序 ID、12 个重复试验 ID、各层候选数及任务与标签哈希均匹配公开记录。该核对未重建向量索引。生成任务只读公开问题和每题 20 个候选段。标签由离线评分程序读取。[固定数据获取](../scripts/prepare.py) · [正式运行器](../benchmarks/evaluation/run.py)

### Generate and Score New Predictions

`python -m benchmarks.evaluation.run` 会联系模型提供方，向其发送问题和检索到的文本，执行四组主实验及固定的重复试验，并产生 API 费用。运行前需配置密钥，检查冻结协议中的模型名称、用量上限、并发数和费率。模型服务版本、缓存及请求时段都会影响新一批结果。历史主实验的 usage 核算为 ¥3.46724696，另有复跑 ¥0.30141328。[费用审计](../results/benchmark/audit.json)

在一批新的预测与调用日志齐备后，`python -m benchmarks.evaluation.score` 读取该批输出、题目标签及候选池，以随附的 MuSiQue 评分模块重新计分，并将汇总写入 `.runtime/evaluation/`。公开历史数值和原图分别位于 `results/benchmark/` 与 `figures/`。[原始评分器来源](../THIRD_PARTY.md) · [统计附录](statistical-tables.md)

## Historical Trace Replay

轨迹级复核要求同批次的任务正文、候选池、句向量索引和各自的原始哈希，也需要对应策略的 `result.json`、逐请求响应和逐工具返回。数据目录使用 `data/baselines/` 与 `data/strategies/`，历史轨迹分别置于 `.runtime/strategies/pilot/` 和 `.runtime/strategies/validation/` 的相应题目及方法子目录。拥有这些配套输入后，可用下列命令在本地复查，不产生模型服务请求。

```sh
mkdir -p .runtime
python -m benchmarks.application.replay --out .runtime/replay.json
```

回放逐轮重建模型请求并读取已保存响应，重新执行检索工具，比较原始答案、循环数、停止原因、请求结构及工具返回。已发布的历史摘要记录 92 条全部匹配、490 次模型请求和 610 次工具动作。公开的逐题分数不含这些请求正文，单靠评分记录可执行的是统计复核。[回放实现](../benchmarks/application/replay.py) · [历史摘要](../results/application/historical-replay.json)
