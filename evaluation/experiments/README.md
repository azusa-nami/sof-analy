# 实验脚本

## 最终长上下文方案

从项目根目录依次运行下列脚本。参数、结果及评估用的社区题对见 [全量实验记录](../../docs/experiments/gpu-dedup/findings.md#当前全量基线)。运行 GPU 阶段需要课程问题表、本地 Qwen 模型权重以及包含 PyTorch、Sentence Transformers 和 PyArrow 的 Python 环境。

| 阶段 | 入口与产物 |
|---|---|
| 向量编码 | `PYTHONPATH=. python evaluation/experiments/rerank_scale.py encode` 分别指定 `--embedding-side document` 和 `--embedding-side query`，输出两套向量分片。 |
| 粗排 | `python -m evaluation.experiments.gpu_quota_candidates` 合并词法排名和向量检索结果，输出直接候选图。 |
| 两跳补候选 | `python -m evaluation.experiments.two_hop_candidates` 先用 `--prepare-retained` 导出保留的直接候选。用判重脚本的 `--score-candidates-only` 打分，再用 `--retained` 和 `--scores` 生成完整候选图。 |
| 判重与成簇 | `python -m evaluation.experiments.gpu_representative_merge` 复用直接候选分数，对新增候选打分并输出 `score_first-clusters.npz`。 |

## 早期词法对照

从项目根目录用 `python -m evaluation.experiments.<脚本名>` 运行。各脚本沿用实验时的输入和输出目录。

| 脚本 | 输入 | 产物 |
|---|---|---|
| `threshold_sweep` | 首轮 `outputs/local` 的构建结果 | `outputs/threshold-experiment/sweep.json` |
| `threshold_refine` | 首轮构建及阈值扫描结果 | 补充阈值区间后的 `sweep.json` |
| `sql_cleaning` | 首轮构建、阈值扫描和 `outputs/sql-cleaning/local` 的 SQL 清洗版构建 | `outputs/sql-cleaning/sweep.json` |
| `scoring_comparison` | `outputs/sql-cleaning/local` 的构建结果 | `outputs/scoring-experiment/comparison.json` |
| `cluster_comparison`、`cluster_report` | 固定样本的本地、集群和模型复核结果 | `outputs/cluster-migration/` 下的对照 JSON 和 Markdown 报告 |

早期阈值脚本的对照断言依赖当时的分词特征和构建产物。当前清洗器已经演进，新构建应按其候选分数重新评估。历史指标见 [阈值扫描](../../docs/experiments/threshold-experiment/findings.md) 和 [SQL 清洗复验](../../docs/experiments/sql-cleaning/findings.md)。集群复现实验见 [集群说明](../../cluster/README.md)。
