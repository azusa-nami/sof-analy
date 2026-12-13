# 早期 PySpark 词法原型

本地原型使用 PySpark。默认抽取 5,000 道题，按问题 ID 返回最多 10 条相似问题、每项相似度，以及所在簇的代表题。问题表共 625,526 行，全部带 `mysql` 标签。答案表可按 `question_id` 查阅原帖上下文，建模特征来自问题表。

## 快速开始

将课程提供的 `so_questions_mysql.parquet` 放在项目根目录，或通过 `--questions` 指定路径。`so_answers_mysql.parquet` 用于原帖上下文核查和共享存储验收。模型权重按各实验的命令下载。

在项目目录中执行。Python 3.12 和 JDK 17 需已安装。在 macOS 上可以用以下命令选择 JDK 17。

```sh
export JAVA_HOME="$(/usr/libexec/java_home -v 17)"
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_local.py build --labels evaluation/pilot_labels.csv --threshold 0.35 --output outputs/sql-cleaning/local
.venv/bin/python run_local.py query --id 1655599 --output outputs/sql-cleaning/local
.venv/bin/python run_local.py evaluate --labels evaluation/pilot_labels.csv --output outputs/sql-cleaning/local
.venv/bin/python -m unittest discover -s tests -v
```

首次运行可由 Spark 从 Maven Central 获取 GraphFrames 0.12.3。也可以把同版本的 `graphframes-spark3_2.12` 和 `graphframes-graphx-spark3_2.12` JAR 放在项目的 `.ivy/jars/`。PySpark 本地模式仍需用回环端口启动 Java 进程和 Python worker。

`build` 接受 `--master`、`--questions`、`--sample-size`、`--output` 和可重复的 `--include-id`。评估 CSV 中的题自动入样。给定新的输出目录可以保存独立运行记录。默认输出 `outputs/local/`。没有判重标注时仍可生成检索结果，聚类状态为 `pending_validation`。显式指定 `--threshold` 会采用给定阈值，结果标记为 `trial`。它可以和 `--labels` 一起使用，让阈值对照沿用同一批题目。

`--scorer` 可以为判重和代表题复核选择同一套打分公式。默认 `baseline` 使用标题、正文、标签三项。实验选项包括 `title-heavy`（提高标题权重）、`specific-tags`（标签交集计算跳过 `mysql`）和 `cross-field`（加入两个方向的标题与对方正文相似度，取其中较高的一项）。切换公式时应同时指定该公式对应的阈值。

## 看懂输出

- `questions/` 包含题目、正文、标签和链接。原始 Parquet 无需改动。
- 标题及正文分词保留 `WHERE`、`OR`、`NOT` 等关键词及比较运算符，并提取 `ORDER BY`、`RENAME COLUMN`、`NOW()` 等固定短语和函数特征。词法召回与精排使用同一套术语。
- `retrieval/` 记录每道题独立排序的 Top-10。总分由标题、正文和标签三项组成，默认权重为 0.55、0.35、0.10。标题和正文用 TF-IDF 余弦相似度，标签用 Jaccard。
- `candidates/` 是无向候选题对和分项得分，`directed_candidates/` 记录每道题保留的有向候选，`baseline/` 是同一候选池里的纯标题排序。标题和正文各用 8 个 MinHash 桶键。超过 200 题的桶被跳过，每个查询保留最多 100 个候选。
- `clusters/` 每道有效题一行。超阈值题对先用连通分量分组，再把每个成员与代表题直接比较。低于阈值的成员独立成组。
- `build.json`、`evaluation.json` 记录参数、用时、指标、错误案例和语义实验结果。`Recall@10` 是每个有已知正例的查询在前十名找回的比例，再对查询取平均。候选召回按无向题对计算。

## 评估口径

`evaluation/pilot_labels.csv` 是根据本地帖子标题和正文整理的 **200 个定向试验题对**。先判断帖子任务，再对同任务和不同任务配对。开发集与留出集按题目及意图组隔离，各 100 对，其中各有 45 个正例。多条题对可能来自同一意图组。标签由 Codex 初审，仍需组员独立复核。报告中的精确率与召回率适用于这份定向样本。

CSV 至少需要 `left_id,right_id,duplicate,split`，其中 `duplicate` 为 0 或 1，`split` 为 `dev` 或 `test`。阈值只用开发集选择，先要求判重精确率至少 85%，再最大化召回，同分选较高的阈值。留出集只用于报告结果。更换标注后应重新运行 build 和 evaluate。

## 可选的语义向量实验

模型目录应有 `tokenizer.json` 和 `model.onnx`。macOS ARM64 可使用模型官方发布的 `model_qint8_arm64.onnx`，其他平台可选官方普通版 `onnx/model.onnx`。以下为 ARM64 下载和运行示例。

```sh
.venv/bin/python -m pip install -r requirements-semantic.txt
HF_ENDPOINT=https://huggingface.co .venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 \
  tokenizer.json onnx/model_qint8_arm64.onnx \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir models/all-MiniLM-L6-v2
cp models/all-MiniLM-L6-v2/onnx/model_qint8_arm64.onnx models/all-MiniLM-L6-v2/model.onnx
.venv/bin/python run_local.py evaluate --labels evaluation/pilot_labels.csv \
  --semantic-model models/all-MiniLM-L6-v2 --semantic-size 1000 --output outputs/sql-cleaning/local
```

句向量实验在同一题库、同一批查询和相同前十名名额下与词法方案对比。记录已知重复题的找回率、额外召回的人工标注负例、编码时间及查询时间。未标注关系保留为未知。生产检索与分簇仍依照上面的 PySpark 词法算法执行。

第一轮指标和实测错例见 [本地实验记录](../evaluation/pilot_findings.md)。SQL 清洗版在开发集上复验了 37 个阈值，推荐保留 `0.35`，详见 [清洗与阈值复验](../docs/experiments/sql-cleaning/findings.md)。

若更看重本地试验的去重召回，可使用评分对照选出的 `title-heavy` 与 `0.39`。该配置在留出集多找回 3 对，并新增 2 对误合并。详见 [评分构成对照](../docs/experiments/scoring-experiment/findings.md)。

```sh
.venv/bin/python run_local.py build --labels evaluation/pilot_labels.csv \
  --scorer title-heavy --threshold 0.39 --output outputs/scoring-experiment/local
.venv/bin/python run_local.py query --id 26544695 --output outputs/scoring-experiment/local
```

## 成对判重模型实验

本地 ONNX 模型用同一输入序列读两道题。先用 `pair-probe` 对固定候选池内的已标注题对比较纯词法、交叉编码器和混合分，再用 Spark 验证临界题对补回和只补入独立题两种策略。两个阶段分别记录题对指标和最终聚类指标。

```sh
HF_ENDPOINT=https://huggingface.co HF_HUB_DISABLE_XET=1 .venv/bin/hf download \
  cross-encoder/quora-distilroberta-base tokenizer.json onnx/model_qint8_arm64.onnx \
  --revision f62e7a4b20b97195c2868e53ec59126df5eac743 --local-dir models/quora-distilroberta-base
cp models/quora-distilroberta-base/onnx/model_qint8_arm64.onnx models/quora-distilroberta-base/model.onnx
printf '%s\n' f62e7a4b20b97195c2868e53ec59126df5eac743 > models/quora-distilroberta-base/revision.txt
.venv/bin/python run_local.py pair-probe --labels evaluation/pilot_labels.csv \
  --output outputs/scoring-experiment/local --model models/quora-distilroberta-base \
  --report outputs/pair-model/pair-probe.json
.venv/bin/python -m evaluation.pair_rescue
```

上述下载命令适用于 ARM64。其他平台可下载同一模型的官方 `onnx/model.onnx`。实验复用 `requirements-semantic.txt` 的依赖，结果见 [成对判重复验](../docs/experiments/pair-model/findings.md)。

## 集群试跑

用 `build --sample-ids <文件>` 锁定试跑样本。文件每行一个问题 ID，`--sample-size` 与清单长度一致。指定 `--shared-output hdfs://…` 时，Spark 将 Parquet 和 checkpoints 写入共享目录，`--output` 保存 Driver 的 `build.json`。小样本可用 `--shuffle-partitions 16`，避免大量小任务。将构建记录与 HDFS Parquet 导出到同一个目录后，可用原有 `evaluate` 评估。

使用 `spark-submit --deploy-mode client` 时，在入口脚本前加 `--jars`，以逗号分隔 GraphFrames 和 GraphFrames GraphX 两个 JAR 的绝对路径。同一次提交用 `--py-files` 分发包含 `so_dedup` 包的 ZIP，并在 Driver 环境安装对应版本的 `graphframes-py`。本轮试跑清单见 [5,000 个问题 ID](../evaluation/sample-ids.txt)。

`python -m evaluation.pair_rescue --guarded-only --build <导出目录> --model <模型目录> --model-threshold 0.02` 可在没有 Spark 的机器上推理。脚本只打分可能参加单题补入的候选，整个复核阶段沿用该构建的词法阈值和原始簇。用 `--output` 选择独立的模型输出目录。

集群提交、推理和核验命令见 [集群复现说明](../cluster/README.md)。本轮的留出集指标和耗时见 [集群迁移与小模型复核报告](../docs/experiments/cluster-migration/findings.md)。早期阈值扫描及评分对照脚本见 [实验脚本说明](../evaluation/experiments/README.md)。
