# System Architecture

一次问答同时产生短答、解释和证据记录。系统用 Run 标识本轮执行，以知识库 revision 标识检索范围，再以工具调用和模型请求的 ID 说明每条引文何时进入上下文。应用入口固定使用 Compact + Plan 策略。独立的评测入口可在相同检索循环上关闭会话上下文与应用引用指令，比较不同策略。[应用入口](../app/main.py) · [评测入口](../benchmarks/evaluation/run.py)

## Retrieval and Reasoning

```mermaid
flowchart TD
    Docs[PDF / Markdown / TXT] --> Encode[解析、分段与句向量编码]
    Encode -->|事务发布| Store[(SQLite WAL)]
    Turn[会话问题] --> S[Service]
    Store -->|本会话最近问答| S
    S --> Agent[BaseAgent + Compact + Plan]
    Agent <--> Client[模型客户端]
    Client <--> Flash[DeepSeek Flash]
    Agent <--> Reg[工具注册表与参数校验]
    Reg <--> Search[关键词、句级语义搜索、段落全文读取]
    Store -->|Run 的知识库快照| Search
    Reg -->|工具 ID、原文与段 ID| Ev[Evidence]
    Client -->|成功请求 ID 与可见工具消息| Ev
    Agent -->|最终解释| Ev
    Ev -->|有效与无效引用| Run[结构化 Run 输出]
    S --> Run
    Run --> Store
    Client <-->|预留、usage 与结算| Store
```

A-RAG 的系统提示和三类工具构成自主检索基线。语义工具用归一化的 CPU MiniLM 句向量匹配查询，每个命中句通过所属段 ID 定位原文。工具适配层在本轮快照上执行搜索和全文读取，校验工具名、参数类型、段 ID、查询长度和返回数量。调用错误也写入 Trace，模型可以根据反馈修改后续动作。[运行时](../src/runtime/runtime.py)

Compact 约束答案类型和粒度，将最短无歧义的短答与证据解释分开。Plan 补充检索决策依据，让模型追踪桥接实体和未解决的关系，选择下一次搜索或全文读取。正式入口将策略绑定为 `plan/none`，并附加应用级引用和会话历史使用说明。最终答案经本地解析得到结构化字段，无额外模型调用。[策略源码](../src/strategies/runtime.py) · [应用配置](../configs/application-profile.json)

## Evidence and Source Identity

| 状态 | 记录依据 | 可回答的问题 |
| --- | --- | --- |
| Recalled | 搜索返回中的段 ID 可在本轮快照中解析。 | 该段是否出现在搜索命中中？ |
| Full Read | 全文工具返回含段 ID 和边界，且正文与快照中的完整段逐字相符。 | 本轮工具是否实际返回整段？ |
| Exposed | 一个成功的模型请求含此前调用对应的工具消息，其中有能逐字匹配原段的片段。 | 哪次请求让该片段对模型可见？ |
| Cited | 从最终解释解析出段 ID，且本轮已有该段的曝光记录。 | 回答中的哪些引用有可核对的来源？ |

搜索片段可直接进入模型请求，也可在读全文后再曝光。一次全文调用可能按 ID 直接读取，或因下一次模型请求失败而止于 Full Read。证据存储为每个段分别维护状态和去重摘录，重复观察仍各有工具事件序号。解释中未曝光或无法解析到已曝光段的 ID 进入 `invalid_citations`。曝光校验建立引用与来源的对应关系。判断其中一句话能否支持特定主张，需要核对原文与关系方向。[证据实现](../src/runtime/evidence.py)

有效引用的 `doc` 和 `passage_id` 定位文档与段，`digest` 是原始文档字节的 SHA-256，可区分同名文档的不同内容版本。PDF 的 `page` 从 1 开始，`start`、`end` 是页内归一化文本的半开字符区间。文本和 Markdown 在统一换行后按整篇计算偏移。引用同时保存标题、源 URL、文件名、`excerpts` 和 `observations`。Run 输出中的 `revision` 标识当时的整个知识库，即使后来替换文档，仍可查看当时的摘录。

## Document Index and Snapshot Isolation

服务接受文本型 PDF 和 UTF-8 编码的 Markdown、TXT。解析器按页提取 PDF 文本，规范空白，优先在段落或句子边界切块，每段最多 1,300 个字符。CPU MiniLM 对段内句子编码，本地索引保存句向量、句序号和所属段 ID。需要 OCR 的扫描页应先转成可提取文本。检索使用内存快照上的向量扫描，适合局部文档集合。[解析与索引](../src/runtime/knowledge.py)

解析与编码在写事务外进行。发布时系统核对文档是否已被并发修改，并在同一写事务中替换文档、段落和向量、递增 revision。内容和元数据均相同的重复导入复用已有段 ID。替换文档生成新的段 ID。删除也更新 revision。每次提问在一个读事务中取得版本、段落、句子和向量，后续全部工具操作复用该快照。[知识库](../src/runtime/knowledge.py) · [存储事务](../src/runtime/storage.py)

## Sessions, Traces and Recovery

同一会话最多同时拥有一个运行中的 Run。历史最多取最近 5 个已回答或拒答的问答，按 Token 预算从近到远截取，默认 700 Token，设为 0 可关闭。历史用于消解指代，本轮有效引用仍须有本轮曝光记录。查询 Run 或 Trace 时同时验证会话 ID 和 Run ID。[会话服务](../src/runtime/service.py)

SQLite 采用 WAL，分别持久化会话、Run、按序事件和费用预留。POSIX 文件锁限制每个库同时由一个服务进程持有。重启时，未完成的 Run 被标记为中断，已落盘的事件和旧答案仍可查询。Trace 将 `model_request`、`model_response`、`tool`、`exposure`、`citations` 及终止事件关联起来。其正文可能包含问题、工具结果和文档片段，应存放在本地运行目录。[存储与恢复](../src/runtime/storage.py)

## Budget and Failure Semantics

默认每轮预算为 ¥0.30、时限 85 秒。原有决策循环最多 8 轮，估算上下文上限 10,000 Token，单次输出最多 512 Token。每次外部请求前按照输入上界及输出上限预留峰值费用，同时核对单轮限额和数据库累计 ¥5 的限额。收到有效 usage 后，客户端按缓存命中输入、未命中输入、输出及请求时段计算实际金额，并独立记录峰值核算额。费率来自冻结配置，是实验使用的计费口径。[模型客户端](../src/runtime/model.py) · [冻结协议](../configs/benchmark-protocol.json)

连接超时和 HTTP 429 最多重试一次，读取超时以及发送状态不明的网络错误终止本轮并保留相应预留。返回值保留 `raw_answer`、`normalized_answer`、`answer_status`、`termination` 和调用计数、费用与耗时，可区分正常回答、UNKNOWN、解析异常、预算耗尽和执行失败。服务面向受信任的本地使用者，接口示例绑定在回环地址。[响应结构](openapi.json)

## HTTP Interface

| 操作 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 查询状态与知识库 revision。 |
| GET、PUT、DELETE | `/documents/{doc_id}` | 读取、导入、替换或删除文档。列表见 `GET /documents`。 |
| POST、GET | `/sessions`、`/sessions/{sid}` | 建立会话或查询本会话的 Run。 |
| POST | `/sessions/{sid}/turns` | 提交问题及可选历史、时间与费用预算，同步返回 Run。 |
| GET | `/sessions/{sid}/runs/{rid}` | 读取保存的问答、有效引用与拒收引用。 |
| GET | `/sessions/{sid}/runs/{rid}/trace` | 查询本轮的有序执行事件。 |

服务启动后，`/docs` 提供交互式 API 文档，`/openapi.json` 返回机器可读契约。[请求示例](../README.md#local-document-qa) · [静态 OpenAPI Schema](openapi.json)
