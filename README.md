# Stack Overflow MySQL 问题去重

项目对 Stack Overflow 的 **625,526 道 MySQL 问题**做去重聚类。系统使用标题、正文和标签，每道题输出一个簇 ID。两道题落在同一簇，表示系统预测两题重复。

## 实验指标

| 指标 | 怎么算 |
|---|---|
| **最终成簇召回率** | 从 Stack Overflow 的 `PostLinks` 中取 `LinkTypeId = 3` 的重复链接，保留两端都在语料里的无向题对并去重，共 **13,775 对**。召回率是其中最终分到同一簇的比例。 |
| **簇内抽样精确率** | 从所有预测同簇的无向题对中等概率、不放回抽 **30 对**，由子代理盲审。明确重复，或同一个核心解法能基本解决两题，都算同题。 |
| **近似 F1** | 对上述抽样精确率和社区成簇召回率取调和平均。社区链接覆盖的是已标注重复，未标注题对仍属未知。 |

社区召回按显式题对计数。例如社区只标了 A–B、B–C，即使三题最终同簇，召回也只计已标注的两对。粗排命中指题对进入候选池，最终成簇召回则以簇归属为准。 [13,775 对社区标注](docs/experiments/gpu-dedup/artifacts/community-evaluation-pairs.json) · [标注来源与切分](docs/experiments/gpu-dedup/artifacts/community-label-inventory.json)

## 最终方案与结果

最终方案先用 **BM25 + Qwen3-Embedding-8B** 召回，并预留 10% 候选预算给两跳补召回。再用 **Qwen3-Reranker-0.6B** 给无向题对打分。合并两个小簇时检查所有跨簇题对，其余合并使用中心题和离中心距离居中的题作为代表。Embedding 输入上限是 1,024 tokens，reranker 每题最多 1,024 tokens，整对最多 2,304 tokens。 [完整配置与实验记录](docs/experiments/gpu-dedup/findings.md#当前全量基线)

| 全量方案 | 最终成簇召回率 | 簇内抽样精确率 | 近似 F1 |
|---|---:|---:|---:|
| 短上下文中位题版 | 1,905/13,775（13.83%） | 10/30（33.3%） | 19.55% |
| **最终长上下文版** | **2,321/13,775（16.85%）** | **24/30（80.0%）** | **27.84%** |

最终版输出 **306,135 个簇**，最大簇有 **888 题**，共预测 **7,651,286 个同簇题对**。盲审的 24 对同题包含 5 对明确重复和 19 对核心解法通用，另有 6 对误合。精确率的 Wilson 95% 抽样区间是 **62.7%–90.5%**。两版各抽 30 对，由不同子代理判读，差值受样本和判读差异影响。 [全量结果](docs/experiments/gpu-dedup/artifacts/full-long-context-evaluation.json) · [30 对盲审记录](docs/experiments/gpu-dedup/artifacts/full-long-context-precision-audit-30.json)

### 下载最终簇归属

[cluster-assignments.csv.gz](results/cluster-assignments.csv.gz) 里每道题一行，按 `question_id` 升序排列。列名是 `question_id,cluster_id`。同簇题共用同一个 `cluster_id`，其值为簇内最小题号。单题簇也保留。

```sh
gzip -dc results/cluster-assignments.csv.gz > cluster-assignments.csv
```

### 项目入口

- [GPU 实验代码](evaluation/experiments/)包含向量编码、候选生成、两跳补召回和 reranker。 [成簇实现](so_dedup/representative_merge.py)
- [早期 PySpark 词法原型](docs/local-prototype.md)保留了本地运行和对照实验说明。 [课堂集群试跑](cluster/README.md)
