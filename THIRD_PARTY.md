# Third-Party Notices and References

本仓库的项目代码使用 MIT 许可证。以下条目列出检索框架、评测数据与评分代码、语义编码器及应用文档的来源和固定版本。[项目许可证](LICENSE)

## A-RAG

Mingxuan Du、Benfeng Xu、Chiwei Zhu、Shaohan Wang、Pengyu Wang、Xiaorui Wang 和 Zhendong Mao 的 *A-RAG: Scaling Agentic Retrieval-Augmented Generation via Hierarchical Retrieval Interfaces* 提出由模型在同一循环中调用关键词搜索、语义搜索与段落读取的框架。上游仓库由 Ayanami0730 发布，项目元数据与 README 声明 MIT 许可。安装脚本检出提交 `a44de6b2216bf6791979c4b6ac4ae106212fa1a6`，本项目在其接口上实现答案与规划提示、证据追踪、应用运行时和实验代码。[论文](https://arxiv.org/abs/2602.03442v1) · [固定代码版本](https://github.com/Ayanami0730/arag/tree/a44de6b2216bf6791979c4b6ac4ae106212fa1a6)

## MuSiQue

Harsh Trivedi、Niranjan Balasubramanian、Tushar Khot 和 Ashish Sabharwal 在 TACL 2022 发表 *MuSiQue: Multihop Questions via Single-hop Question Composition*。本项目从 MuSiQue-Ans v1.0 开发集构建题级候选池，采用官方答案及支持段评分。`benchmarks/vendor/metrics/` 中的三个模块保留官方提交 `922ac98f19a201998dbdae6d7f2887a5258dbdeb` 的源码与 CC BY 4.0 许可。答案评分模块保留对 AllenNLP SQuAD 评测代码的原始署名。[论文](https://aclanthology.org/2022.tacl-1.31/) · [评分器原始版本](https://github.com/StonyBrookNLP/musique/tree/922ac98f19a201998dbdae6d7f2887a5258dbdeb/metrics) · [许可原文](benchmarks/vendor/LICENSE-MuSiQue)

## Sentence Transformers and MiniLM

语义检索使用 Sentence Transformers 的 `all-MiniLM-L6-v2` 编码器。模型卡标明 Apache-2.0 许可。安装脚本从发布者固定版本下载权重与配置，并校验权重 SHA-256。模型与句索引均在本地 CPU 上使用。[模型卡与固定版本](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) · [资源获取脚本](scripts/bootstrap.py)

## Document Corpus and Derived Results

应用验证使用 A-RAG、RAG、IRCoT 和 ALCE 四篇论文，以及固定版本的上游 A-RAG README。语料清单给出来源 URL、版本与文件哈希，`bootstrap.py --corpus` 按清单从原发布者获取。各原件的进一步分发适用相应来源的许可条件。[五文档语料清单](configs/corpus-manifest.json)

随仓库分发的实验产物包括题目标识、逐题数值、聚合指标、图件及验收摘要。开发集正文、模型权重、完整论文及原始模型请求各有单独的获取或复核条件。[数据获取与复现说明](docs/reproducibility.md)
