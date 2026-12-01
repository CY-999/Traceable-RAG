# Traceable Retrieval-Augmented Generation for Multi-Hop Question Answering

Traceable-RAG 研究如何沿桥接实体检索多跳问题的答案，并让读者从回答追溯到模型实际见过的原文。项目在 A-RAG 的分层检索循环中引入简洁答案生成（Compact）与关系感知规划（Plan），并实现带版本化知识库、会话和逐请求证据记录的科研文档问答服务。在 MuSiQue-Ans 开发集独立留出的 102 道题上，Compact + Plan 相比 Original A-RAG 将严格命中由 36 题提高到 56 题，Answer F1 提高 17.3 个百分点，Support F1 保持在约 86.8%。[逐题统计](results/benchmark/scored-items.json) · [实验报告](docs/experiments.md)

## Research Background

多跳问题中，第一段给出的实体往往只是下一次检索的线索。例如，问题从一位作者出发，最终询问的是与作者相关的赛事。系统需要在不同段落中绑定正确的实体、辨明关系方向，并判断何时已经到达题目要求的终点。检索器返回了哪个段落、模型实际读到了哪句话、生成的短答能否匹配所问对象，这三件事需要分别观察。

A-RAG 允许模型根据当前证据选择搜索或阅读全文。在本项目的 40 题诊断样本中，Original A-RAG 在 35 题召回了全部标注支持段，严格答对 15 题。对其中 4 题改变全文读取选择后，支持段的全文覆盖从 41.7% 提高到 100%，两组都没有严格命中。这些观察引出了两个可分别检验的问题。模型能否持续跟踪目标关系？最终短答的粒度是否符合题目要求？[诊断与案例](docs/experiments.md#diagnostic-evidence)

在科研文档问答中，使用者还需要知道引文来自哪一版文档、哪一次工具调用，以及哪些片段真正进入了模型请求。项目在同一推理循环外接入证据追踪、知识库更新、会话隔离与预算控制，使读者可以从一条回答回到当时可见的原文。[系统设计](docs/architecture.md)

## Methodology

### Hierarchical Retrieval

上游 A-RAG 提供 `BaseAgent` 和三种互补的工具。关键词搜索返回命中段及匹配片段。语义搜索在 CPU 上用 MiniLM 编码查询，检索句向量，再按句子所属段落返回命中内容。全文读取按段 ID 展开原文。模型在同一循环内选择工具，将工具返回写入下一次决策的上下文。它可以从搜索片段直接回答，也可以读取整段或沿新实体继续查询。[上游实现](https://github.com/Ayanami0730/arag/tree/a44de6b2216bf6791979c4b6ac4ae106212fa1a6) · [本项目的工具适配](src/runtime/runtime.py)

### Compact Answer Generation

Compact 将最终输出拆为 `Answer` 和 `Evidence`。前者按问题要求的类型和粒度给出最短且无歧义的实体、数值、名称或短语，列表题只列出所需项目。后者容纳推导、限定信息、别名及引用。研究中出现过证据相同、工具次数相同，模型仅因将整句改成赛事名而获得严格命中的情况。消融实验可衡量这种输出约束对答案指标的影响。[策略指令](src/strategies/runtime.py) · [案例分析](docs/experiments.md#case-analysis)

### Relation-Aware Planning

Plan 在 Compact 指令之后要求模型识别最终目标和所需关系，从可搜索的实体出发，每次读到证据后区分已建立的桥接关系与尚缺的一环。下一次查询围绕缺失关系展开，也可读取已有命中的全文。链条停滞时重新检查实体歧义，证据已支持终点时作答。正式应用采用 `policy="plan", post="none"`，两条提示沿用原有 Agent Loop 和模型参数，答案直接来自本轮生成，无额外后处理模型调用。[策略配置](configs/strategy-freeze.json) · [应用入口](app/main.py)

### Evidence Tracking & Citation Validation

每次工具调用以 `tool_call_id` 关联其返回内容。成功模型请求再以 `request_id` 关联此次呈现的工具消息。运行时按段记录四个状态，各自的判定条件如下。[证据实现](src/runtime/evidence.py)

| 状态 | 触发条件 |
| --- | --- |
| Recalled | 段 ID 出现在关键词或语义搜索结果中。 |
| Full Read | 全文读取工具的返回体包含该段完整原文。 |
| Exposed | 成功模型请求包含对应工具消息，且返回内容中有片段可与本轮快照的段落逐字匹配。 |
| Cited | 最终解释引用了该段 ID，校验时该段已有 Exposed 记录。 |

例如，搜索命中的一句话可以被曝光并引用，期间无需全文读取。直接按 ID 读取的段落，也可以只有 Full Read 记录，随后向模型发送工具结果时发生超时。每条有效引用附带文档 ID、段 ID、文档内容哈希、来源、页码（PDF）、归一化文本中的字符区间、摘录及工具事件序号。读者可结合 Run 的知识库版本定位原文，再判断原文是否支持答案中的具体主张。[来源与曝光判定](docs/architecture.md#evidence-and-source-identity)

### System Implementation

```mermaid
flowchart LR
    Client[客户端] --> API[FastAPI]
    API --> Ingest[文档解析与 CPU MiniLM 索引]
    Ingest -->|事务发布| DB[(SQLite WAL)]
    API --> Run[Session 与 Run]
    DB -->|本会话历史| Run
    DB -->|同一版本快照| Tools[搜索与全文读取]
    Run --> Loop[A-RAG Agent Loop + Compact + Plan]
    Loop <--> Tools
    Loop <--> Model[DeepSeek Flash 客户端]
    Model <-->|预算预留与结算| DB
    Tools -->|命中、全文及事件 ID| Evidence[按段记录证据]
    Model -->|成功请求与工具消息| Evidence
    Loop -->|最终解释中的段 ID| Evidence
    Evidence -->|校验引用与摘录| Result[结构化回答和 Trace]
    Result --> DB
```

FastAPI 支持 PDF、Markdown、TXT 的导入、替换和删除。服务先完成分段与句向量计算，再以一次 SQLite 事务发布新版本。正在进行的问答始终读取同一份快照。会话提供有界历史以解析指代，每一轮独立采集支持本轮答案的证据。SQLite WAL 保存 Run、事件及费用记录，重启后可辨认中断任务。客户端逐请求预留预算，按返回的 Token usage 结算，对连接超时和限流实施有界重试。回答、拒答、解析异常、预算耗尽及执行失败均有结构化状态。[接口定义](docs/openapi.json) · [系统设计](docs/architecture.md)

## Experimental Results

### Experimental Setup

从 MuSiQue-Ans v1.0 开发集独立留出 102 题，其中两跳 60 题、三跳 30 题、四跳 12 题。官方测试集未参与抽样或评测。按冻结协议排除已使用的 85 题、上游已发布题目及重复推理组件，每道题的四种方法共享 20 个候选段。Iterative RAG 执行三轮固定语义检索。其余三组复用相同的自主检索循环，最多 8 轮决策，估算上下文预算为 10,000 Token。四组均采用 CPU MiniLM 和 DeepSeek Flash，关闭 thinking，温度为 0，单次输出上限 512 Token。评测使用无会话历史、无应用附加引用指令的 compatibility runtime。应用在独立文档库上的验证见下文。[冻结协议](configs/benchmark-protocol.json) · [样本清单](configs/benchmark-selection.json)

Answer EM 衡量归一化短答能否严格匹配参考答案或别名，Answer F1 衡量词元重叠，Support F1 比较输出所引用的段 ID 与标注支持段集合。API 费用按请求时段、命中缓存和未命中缓存的输入 Token 及输出 Token 核算。置信区间按跳数分层，以题为单位对两种策略成对重采样 10,000 次，取百分位 95% CI。所有差值均以未舍入的逐题统计计算。[评分与统计表](docs/statistical-tables.md)

### Main Results

| Method | Answer EM | Answer F1 | Support F1 | API Cost (CNY) |
| --- | ---: | ---: | ---: | ---: |
| Iterative RAG | 37.3% | 41.4% | 75.4% | 0.40460 |
| Original A-RAG | 35.3% | 49.0% | 86.7% | 1.06869 |
| Compact | 49.0% | 60.5% | 86.5% | 0.96782 |
| **Compact + Plan** | **54.9%** | **66.2%** | **86.8%** | **1.02615** |

对比 Original A-RAG，Compact + Plan 新增 22 题严格命中，另有 2 题从命中转为失分，净增 20 题。Answer EM 提升 **19.6 个百分点**（95% CI [11.8, 28.4]），Answer F1 提升 **17.3 个百分点**（[11.1, 23.7]）。两组 Support F1 相近，标注支持段召回率由 96.8% 变为 95.5%。在这一候选池设置下，答案质量的变化主要体现在给定证据之后的环节。[完整统计](results/benchmark/summary.json)

![四组方法在答案、支持段与证据曝光指标上的表现](figures/overall.svg)

### Ablation & Multi-Hop Analysis

单独加入 Compact 后，EM 提高 **13.7 个百分点**（95% CI [5.9, 21.6]）。在 Compact 上加入 Plan，EM 进一步提高 **5.9 个百分点**（[−1.0, 12.7]）。区间包含零，关系提示的独立增益仍有不确定性。Compact + Plan 在两、三、四跳题上的 Answer F1 分别为 67.2%、63.5% 和 68.5%。四跳层仅有 12 题，个别题目的变化对均值影响较大。[分跳结果](figures/hops.svg)

![答题策略之间的配对差值及分层 Bootstrap 置信区间](figures/ablation.svg)

### Computational Efficiency

Compact + Plan 每题平均 5.05 次模型请求、5.68 秒，Original A-RAG 为 4.85 次、5.56 秒。总 Token 增加 5.2%，其中缓存命中的输入从 991,744 增至 1,080,960，较贵的未命中输入和输出均减少，usage 核算费用下降约 4.0%。Iterative RAG 的固定流程每题只需 3 次请求，102 题合计 ¥0.40460，对应 Answer F1 为 41.4%。[资源明细](docs/statistical-tables.md) · [费用审计](results/benchmark/audit.json)

### System Validation

独立应用验收使用五份公开论文和技术文档，共 281 个段落、3,577 个句向量。18 项固定任务通过 17 项，共返回 72 条通过曝光校验的来源引用。另有 7 项注入式工程测试，覆盖工具、会话、持久化、异常及预算边界。历史兼容性检查记录了 92/92 条冻结轨迹回放通过，逐项比较了 490 次模型请求和 610 次工具动作。[应用验收记录](results/application/audit.json) · [历史回放记录](results/application/historical-replay.json)

## Repository Structure

| 目录 | 阅读入口 |
| --- | --- |
| `src/` | 基线、Compact 与 Plan 策略，以及模型、证据、知识库和存储运行时。 |
| `app/` | FastAPI 服务与正式问答契约。 |
| `benchmarks/` | 基线诊断、策略实验、应用验收、正式抽样与评分，及 MuSiQue 评分器。 |
| `configs/` | 协议、历史冻结清单、公开样本选择、应用配置与语料来源。 |
| `results/`、`figures/` | 逐题记录、汇总、费用审计、应用验收和五张科研图表。 |
| `tests/`、`scripts/` | 注入式系统测试、固定资源获取与公共服务适配。 |
| `docs/` | [系统设计](docs/architecture.md)、[实验分析](docs/experiments.md)、[统计附录](docs/statistical-tables.md)、[复现指南](docs/reproducibility.md)与 [OpenAPI Schema](docs/openapi.json)。 |

## Installation & Usage

首次获取仓库时，在本地执行以下命令，再从仓库根目录选择统计复核或文档问答。

```sh
git clone https://github.com/CY-999/Traceable-RAG.git
cd Traceable-RAG
```

### Public Result Verification

在仓库根目录使用 Python 3.12 和 NumPy 即可从公开逐题记录复核主实验、分跳结果和配对区间，无需 API 密钥。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5
python -m benchmarks.evaluation.verify_public
```

### Local Document QA

完整运行时的已验证环境为 Python 3.12、macOS ARM64，服务使用 POSIX 文件锁。以下命令从仓库根目录执行，需要 Git 和 curl。资源脚本获取固定版本的 A-RAG、MiniLM 和分词器。将 DeepSeek 密钥设置为环境变量 `DEEPSEEK_API_KEY`，或填入本地 `.env`。在线问答会将问题、相关历史和已选片段发送至 DeepSeek，并产生 API 费用。

```sh
python scripts/bootstrap.py
python -m pip install -r environment.lock
python -m pip install --no-deps ./upstream/arag
python -m pip check
cp .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

在另一终端导入一段示例文档，创建会话，查询回答的引用和对应的执行记录。

```sh
BASE=http://127.0.0.1:8765
curl -fsS "$BASE/health"
curl -fsS -X PUT "$BASE/documents/notes" -H 'X-Filename: notes.md' \
  -H 'Content-Type: text/markdown' --data-binary 'The study evaluated 102 questions from the MuSiQue development set.'
SID=$(curl -fsS -X POST "$BASE/sessions" | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
RUN=$(curl -fsS -X POST "$BASE/sessions/$SID/turns" -H 'Content-Type: application/json' \
  -d '{"question":"How many questions did the study evaluate?"}')
RID=$(printf '%s' "$RUN" | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -fsS "$BASE/sessions/$SID/runs/$RID" | python -c 'import json,sys; r=json.load(sys.stdin)["output"]; print(r["answer_status"],r["normalized_answer"],r["citations"])'
curl -fsS "$BASE/sessions/$SID/runs/$RID/trace"
```

完整依赖安装后，`python -m unittest discover -s tests -v` 运行无外部模型调用的系统测试。五文档语料导入、基准数据重建、轨迹回放的输入要求及用法见[复现指南](docs/reproducibility.md)。

## Acknowledgements

感谢 A-RAG 作者提供 Agent Loop 与分层检索接口，MuSiQue 作者提供多跳问题、支持段标注和评分机制，Sentence Transformers 社区提供 MiniLM 编码器。应用示例语料包含 RAG、IRCoT、ALCE 和 A-RAG 的论文及 A-RAG 技术文档。本项目源码使用 MIT 许可证，随附的 MuSiQue 评分模块保留 CC BY 4.0 署名与许可。[项目许可证](LICENSE) · [第三方来源、版本与许可证](THIRD_PARTY.md)
