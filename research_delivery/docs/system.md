# 系统设计

## 模块与执行边界

```mermaid
flowchart TD
    U[本地客户端] --> API[FastAPI · 正式 Turn]
    API --> S[Service · Session 与 Run]
    S --> DB[(SQLite WAL)]
    S --> L[上游 BaseAgent · 冻结 Plan 提示]
    L <--> M[ObservedClient / Flash]
    M <--> B[预算预留与结算]
    B --> DB
    L <--> T[ToolRegistry · 参数校验]
    T <--> K[关键词 / 句向量 / 全文]
    DB -->|事务快照| K
    D[PDF / Markdown / TXT] --> P[分块 + CPU MiniLM]
    P -->|单事务发布| DB
    T --> E[Evidence Store]
    M -->|实际提交的工具消息与响应 ID| E
    E --> A[短答 / 状态 / 引用]
    A --> DB
    S -->|任务、Trace、来源| API
```

| 模块 | 运行职责 |
|---|---|
| [正式入口](../app.py) | 复用原 FastAPI 工厂和生命周期，只替换问答路由契约。未知字段拒绝，服务端传入 plan。原实验工厂及冻结文件仍可用于回归 |
| [策略](../../phase3/runtime.py) 与 [运行时](../../phase4/runtime.py) | 在上游系统消息后依次附加精简答案、关系感知和应用引用指令；调用原 BaseAgent；复用三类工具，检查参数和工具结果；返回结构化输出 |
| [知识库](../../phase4/knowledge.py) | 导入文档、保留页与字符偏移、计算句向量、生成版本快照；按上游规则将句级命中映射回段 |
| [证据管理](../../phase4/evidence.py) | 将候选、真正可见的原文和工具事件关联，在收尾时解析、校验引用 |
| [服务](../../phase4/service.py) 与 [存储](../../phase4/storage.py) | 组织会话上下文、Run、事件与费用状态；持久化失败、预算耗尽和中断 |
| [模型客户端](../../phase4/model.py) | 生成工具调用请求、设置截止时间、有界重试，按 usage 对账 |
| [正式实验](../../phase5/run.py) | 用兼容模式在隔离候选池上比较四臂；评分程序单独读取标签 |

## 一轮问答

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as Service
    participant D as SQLite
    participant A as BaseAgent
    participant F as Flash
    participant E as Tools / Evidence
    C->>S: 问题、Session、预算
    S->>D: 建 Run，取 revision 与本会话历史
    S->>A: 上下文内的问题 + Plan + 应用指令
    loop 模型决策，最多八轮
        A->>D: 预留本次请求上界
        A->>F: 消息、工具定义
        F-->>A: 工具动作或答案、usage
        A->>D: 写响应和结算
        A->>E: 执行动作，写观察与段落位置
        E-->>A: 返回本轮片段或全文
    end
    A->>E: 按成功模型请求确认曝光，校验最终引用
    A->>D: 答案、状态、指标、终止原因
    S-->>C: Run ID + 结构化响应
```

**证据。** 搜索返回段 ID 时记录 recalled，全文工具实际返回完整段时记录 full_read。模型请求成功后，工具消息中能逐字匹配本次快照的片段才进入 exposed。只有解释中指向本轮已曝光段的引用进入 cited；非法 ID 进入 invalid_citations。片段去重，重复观察各自保留事件序号。同一段可只曝光一句，也可由模型直接按 ID 全文读取。来源带文档 ID、段 ID、页、归一化字符区间、内容哈希和摘录。缺失的关系和实体混淆仍须结合原文判断。[证据实现](../../phase4/evidence.py)

**快照与会话。** 向量与段落在事务外准备，在一次 SQLite 事务内与文档版本一同发布。一次 Run 的所有检索读取同一 revision。相同导入保留 ID，新版本使用新段 ID；旧任务保留当时的摘录。历史最多取本 Session 最近 5 个可用问答，默认 700 Token，可传 0；历史用于解指代。证据在每个 Run 内重新认定。文件锁限制每库一个服务进程，启动时将未完成任务标记为中断。进程退出后的结果与 Trace 可按 Session 和 Run 查询。[存储](../../phase4/storage.py) · [服务](../../phase4/service.py)

**预算和响应。** 8 轮、估算上下文上限 10,000 Token、单响应 512 Token。循环或上下文达到上限时由上游强制作答。单请求预留峰值费用，明确未送达的连接超时最多再试一次，结算依据缓存命中、未命中和输出用量；发送状态不确定时保留预留。默认单题 0.3 元，数据库累计预算沿用 Phase 4 的 5 元。返回 raw_answer、normalized_answer、answer_status，以及单列的 termination、工具数、费用和耗时。带解释的 UNKNOWN 通过短答字段识别；解析异常、执行失败与金额耗尽单列。Trace 关联请求、工具、曝光与引用。该接口面向本机受信用户，历史和日志含问题与可见正文。[客户端](../../phase4/model.py) · [正式 Schema](../checks/openapi.json)
