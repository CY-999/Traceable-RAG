# Experimental Evaluation

本实验考察检索循环能否找到标注支持段、模型如何将可见证据组织为短答，以及文档问答应用能否返回可核对的引文。前两项在同一批 MuSiQue 开发题上进行配对比较，后一项使用独立的科研文档库和固定验收任务。[正式实验协议](../configs/benchmark-protocol.json) · [逐题数值](../results/benchmark/scored-items.json)

## Diagnostic Evidence

40 道独立诊断题均使用 20 段候选池。单轮基线、固定迭代检索与 Original A-RAG 分别严格命中 6、12、15 题。Original 在 35 题中召回了全部标注支持段。14 题存在已召回但未全文读取的段，其中 7 题仍严格命中。另选 4 题改变全文读取选择，将标注支持段的全文覆盖从 41.7% 提高到 100%，两组 EM 均为 0/4。这组小规模干预提示，单纯增加全文覆盖不足以解决样本中的目标识别与答案表达问题。[诊断程序](../benchmarks/baselines/diagnose.py) · [基线协议](../configs/baseline-protocol.json)

在 15 个严格命中的回答中，人工核读仍发现 4 题缺少必要关系，另有 1 题存在歧义。答案字符串、模型对证据的可见性和推理链的充分性因此分别计量。Compact 对答案字段施加类型和粒度约束，Plan 引导模型沿未解决的关系选择下一步检索，两者通过相邻策略之间的配对比较估计增量。[策略指令](../src/strategies/runtime.py) · [策略协议](../configs/strategy-protocol.json)

## Experimental Design

从 MuSiQue-Ans v1.0 开发集的可回答问题中抽样。首先排除已使用的 85 道题以及上游已发布题目的标识与题面，再按分解步骤 ID 和实例化子问题排除共享组件。对每个跳数层按题号排序，用种子 510773 打乱，优先抽取稀缺的四跳题，并在样本内继续排除重复组件。协议目标为两跳 60、三跳 30、四跳至多 30。实际约束下接受 60、30、12 题，共 102 题。复跑子集取各层最先接受的 4 题。全部结果来自开发集留出样本，官方测试集未参与。[抽样代码](../benchmarks/evaluation/sample.py) · [有序样本与输入指纹](../configs/benchmark-selection.json)

每道题的四组方法使用相同的 20 个候选段、CPU MiniLM 编码器和 DeepSeek Flash 模型。Iterative RAG 固定执行三轮语义检索，每轮搜索前 6 个候选并最多读取两个新段。Original A-RAG 保留原始提示与工具，Compact 添加短答约束，Compact + Plan 再加入关系提示。三组自主策略最多 8 轮决策，估算上下文预算 10,000 Token。模型温度为 0，关闭 thinking，单次输出最多 512 Token。生成过程只读取问题和候选池，标注在离线评分时使用。[运行器](../benchmarks/evaluation/run.py) · [评分器](../benchmarks/evaluation/score.py)

评分器按冻结的短答抽取规则提取答案，再以 MuSiQue 官方归一化和参考别名计算 Answer EM 与词元级 Answer F1。Support F1 衡量完整输出中引用的段 ID 与标注支持段集合的重叠。另按题计算支持段被搜索召回、曝光、全文读取的比例。执行失败计入固定分母，答案与支持指标记零。API 费用基于成功响应的 usage、缓存状态及请求时段。兼容运行时关闭会话历史和应用级附加指令，应用端则只接收通过曝光校验的引用。[评分器来源](../THIRD_PARTY.md) · [数据汇总](../results/benchmark/summary.json)

对同一道题的两个结果先求差，在两、三、四跳层内按原层大小分别有放回抽样，再将各层合并计算平均差。使用种子 510773、10,000 次重采样，取百分位 95% CI。表中差值由未舍入的逐题值计算。[分层配对结果与胜平负](statistical-tables.md)

## Main Results

| Method | Exact Hits | Answer EM | Answer F1 | Support F1 | API Cost (CNY) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Iterative RAG | 38/102 | 37.3% | 41.4% | 75.4% | 0.40460 |
| Original A-RAG | 36/102 | 35.3% | 49.0% | 86.7% | 1.06869 |
| Compact | 50/102 | 49.0% | 60.5% | 86.5% | 0.96782 |
| Compact + Plan | 56/102 | 54.9% | 66.2% | 86.8% | 1.02615 |

相对 Original，Compact + Plan 的 EM 新增命中 22 题、持平 78 题、失去命中 2 题，平均提升 19.6 个百分点（95% CI [11.8, 28.4]）。Answer F1 提升 17.3 个百分点（[11.1, 23.7]）。同一比较的 Support F1 差为 +0.2 个百分点（[−1.9, 2.1]），标注段召回率为 95.5% 对 96.8%。题级结果支持两组之间的答案差异，对支持段覆盖提升的证据有限。[机器可读指标](../results/benchmark/final-metrics.json) · [主结果图](../figures/overall.svg)

## Ablations and Reasoning Depth

| 策略变化 | EM 差，百分点（95% CI） | Answer F1 差，百分点（95% CI） |
| --- | ---: | ---: |
| Original → Compact | +13.7 [5.9, 21.6] | +11.5 [5.3, 18.0] |
| Compact → Compact + Plan | +5.9 [−1.0, 12.7] | +5.8 [−0.9, 12.6] |

短答约束单独带来的 EM 和 F1 增益均有正向区间。关系指令在 Compact 基础上的点估计同样为正，但区间同时包含零和负值。前者可改变可评分短答的表述。后者可能影响检索与作答的多个决策。该对照识别的是策略整体的增量，不能仅从 EM 判断中间推理链是否完整。[消融图](../figures/ablation.svg)

| 跳数 | 题数 | Original Answer F1 | Compact Answer F1 | Compact + Plan Answer F1 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 60 | 57.2% | 65.7% | 67.2% |
| 3 | 30 | 39.8% | 60.1% | 63.5% |
| 4 | 12 | 30.9% | 35.2% | 68.5% |

四跳层中严格命中由 Original 的 2/12 增至 Compact + Plan 的 7/12。在这一层，一题即相当于 8.3 个百分点的 EM，样本量限制了对推理深度与策略收益之间关系的估计。[分跳图](../figures/hops.svg) · [全方法分层统计](statistical-tables.md)

## Resource Use and Repeatability

| Method | 总 Token | 输入缓存命中 / 未命中 | 输出 Token | 请求数/题 | 平均秒/题 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Iterative RAG | 196,946 | 25,984 / 160,690 | 10,272 | 3.00 | 2.47 |
| Original A-RAG | 1,333,308 | 991,744 / 283,916 | 57,648 | 4.85 | 5.56 |
| Compact | 1,320,994 | 1,022,336 / 243,723 | 54,935 | 4.87 | 5.48 |
| Compact + Plan | 1,402,371 | 1,080,960 / 264,730 | 56,681 | 5.05 | 5.68 |

Compact + Plan 相对 Original 的总 Token 增加约 5.2%，平均耗时增加 0.12 秒，未命中缓存的输入减少 19,186 Token。按历史 usage 核算的费用下降约 4.0%。固定三轮的 Iterative RAG 使用最少的请求和 Token，同时在支持段与答案 F1 上低于三种自主策略。[成本与答案质量](../figures/cost.svg)

主实验总费用为 ¥3.46724696。Original 和 Compact + Plan 各在预定的 12 题上重复执行，总计另耗 ¥0.30141328。Original 的严格命中两次均为 4/12。Compact + Plan 从 5/12 变为 6/12，5 题短答发生变化。两批合计 1,945 次请求，usage 核算 ¥3.76866024，未结预留为零。收尾时账户余额查询超时，因此费用采用请求用量口径。主实验 Original 有 1 次、Compact + Plan 有 2 次输出达到长度上限，Compact 有 1 题解析异常。复跑另有 2 次长度上限。相应题目与使用量均保留在统计中。[费用审计](../results/benchmark/audit.json) · [复跑统计](statistical-tables.md)

## Case Analysis

| 题号 | 逐题阅读所得 |
| --- | --- |
| `2hop__424294_19033` | 三种自主策略取得作者和赛事相关证据，工具次数相同。Original 用完整句子作答，Compact + Plan 只给出赛事名，与参考答案严格匹配。 |
| `2hop__189094_612080` | 原文说明球员的历史联赛经历。Compact + Plan 将目标理解为当前联赛，因缺乏对应证据拒答，失去 Original 的严格命中。 |
| `4hop1__107309_457883_650651_7262` | Compact + Plan 给出 Walter Sabo 并得到 EM 命中，但可见文本不足以建立所问的节目创作和工作地点关系。 |

案例从严格命中变化、拒答转命中和稳定正确或错误等预定集合中选择，每个集合依题号的带种子哈希取至多两题，合并去重后定向核读。标签可重叠，标签计数只描述已核读的问题。三例分别说明答案表达、关系解释和证据充分性对结果的不同影响。[案例标签](../results/benchmark/review-tags.json) · [标签分布图](../figures/attribution.svg)

## Application Validation

真实应用验收导入四篇公开论文与一份技术文档，包含 281 段和 3,577 个句向量。18 项固定测试中 17 项通过，共 71 次模型请求、72 条有合法曝光来源的引用，usage 核算费用 ¥0.21438928。A17 同时出现验收短语漏配和回答语义偏强的问题，将“可以使用不同文档”表述为必然。验收计数衡量给定文档库和任务上的应用行为。[语料清单](../configs/corpus-manifest.json) · [验收任务](../configs/application-tasks.json) · [验收记录](../results/application/audit.json)

7 项注入式工程测试覆盖工具校验、重复和无效引用、超时与重试、预算、文档更新、会话隔离、中断恢复及循环上限。另一次历史回放对 92 条轨迹逐项比较原始回答、停止原因、循环数、490 次请求及 610 次工具调用，记录为 92/92 通过。回放使用历史响应并重新执行本地工具，检验实现对记录的兼容性。正式 MuSiQue 结果来自每题独立候选池的 compatibility runtime，二者各有独立的输入与判据。[系统测试](../tests/test_system.py) · [历史回放记录](../results/application/historical-replay.json)
