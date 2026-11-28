# CorpusPilot

CorpusPilot 是面向模型能力提升的数据构建、训练与评测工具集。它将资料采集、搜索规划、Spark 数据加工、继续预训练、监督微调和模型评测串联，帮助使用者围绕自己的任务组织数据并追踪模型变化。项目以代码生成任务为示例，提供代码执行评测流程。

## 工作流程

1. 使用 Scrapy 采集技术文档，保留网页快照、来源链接、版本与结构化片段。
2. 基于训练任务的失败记录检索相关文档；可使用兼容 OpenAI 格式的模型 API 辅助规划搜索。
3. 使用 Spark 关联片段、快照与检索记录，筛选文档并保留来源信息。
4. 将选出的文本与代码组织成训练配方，对本地模型进行 LoRA 继续预训练和 SFT。
5. 执行生成代码中的测试并逐题对比模型结果，分析通过、失败和能力变化。

## 安装

需要 Python 3.10 或以上版本。Spark 工作需要 Java 与 Spark；模型训练需要支持 BF16 的 NVIDIA GPU 和兼容 CUDA 的 PyTorch。

```bash
git clone https://github.com/CKTtari/CorpusPilot.git
cd CorpusPilot
python -m pip install -e ".[crawl,spark,training]"
```

可在 `configs/crawl-python.yaml` 修改采集起点、允许的主机、范围和速率。运行：
```bash
search-data crawl-structured --config configs/crawl-python.yaml --data-dir data
```

采集结果位于 `data/collections/<name>/`，包含原始快照、文档与分块。搜索命令和输入参数可使用 `--help` 查看：
```bash
python scripts/plan_doc_feedback.py --help
python scripts/plan_feedback_api_search.py --help
spark-submit scripts/spark_midtraining_documents.py --help
```

如使用模型规划搜索，将 `configs/teacher.env.example` 复制到本地安全位置并填写 API 地址、模型名和密钥；该文件中的凭据仅保存在本地。

## 根据失败反馈采集和加工

准备 JSONL 格式的失败记录，每条记录包含唯一的 `task_id`、任务描述、模型输出和执行反馈，例如：

```json
{"task_id":"case-1","question_text":"处理缺失值后按列分组","model_completion":"...","feedback_exception":"ValueError","feedback_message":"..."}
```

参考 `configs/source-catalog.example.json` 配置文档入口、版本、可选数据集和社区搜索源。系统根据失败反馈选择来源并提出搜索线索，在文档索引中定位页面；每轮根据采集结果更新计划，已入库片段可通过 `--existing-chunks` 提供。Spark 将快照、内容片段和搜索线索关联，生成保留来源与版本的文档池：

```bash
python scripts/run_catalog_dataflow.py --failures failures.jsonl \
  --catalog configs/source-catalog.example.json --env .env \
  --output artifacts/collection --data-root data --spark-submit spark-submit \
  --reference-jsonl evaluation.jsonl answer_text
```

`--reference-jsonl` 接收用于查重的评测参考文本及其字段名；Parquet 可使用 `--reference`。输出目录的 `summary.json` 和各阶段日志记录采集与处理结果，按来源生成 `spark-<来源ID>/pool.parquet`。Windows 用户也可配置 `--wsl-distribution`、`--spark-home-wsl` 和 `--java-home-wsl`，对应结果位于 `spark-<来源ID>/output/pool.parquet`。

## 从文档构建可执行训练样本

从文档池提取代码示例，恢复同一函数定义下需要的前序上下文，并生成代码变异及执行检查：

```bash
python scripts/prepare_document_repairs.py \
  --pool artifacts/collection/spark-pandas-docs-15/pool.parquet \
  --output artifacts/repairs --recover-imports --recover-context \
  --matched-only --variants-per-example 4
```

对于包含数值数组的文档，可以生成支持数值容差、形状及类型检查的执行用例；在后续执行命令中将 `tests.jsonl` 替换为 `tests-numeric.jsonl`：

```bash
python scripts/prepare_numeric_doctest_checks.py --tests artifacts/repairs/tests.jsonl \
  --output artifacts/repairs/tests-numeric.jsonl
```

在 Linux 环境准备执行示例所需的依赖，使用隔离执行器检验原例和变异代码。`CODE_SANDBOX_NUMPY_SITE` 指向 NumPy 所在的 Linux Python 3.10 `site-packages`，`--ds1000-site` 指向同版本的 pandas 等依赖目录。记录实际执行环境的包版本到 `runtime-versions.json`，例如 `{"pandas":"1.5.3"}`：

```bash
python scripts/evaluate_mbpp_wsl.py --samples artifacts/repairs/samples.jsonl \
  --tests artifacts/repairs/tests.jsonl --output artifacts/checks \
  --task-label MBPP --source-quality-check --ds1000-site /path/to/site-packages
python scripts/annotate_document_runtime.py --candidates artifacts/repairs/candidates.jsonl \
  --versions runtime-versions.json --output artifacts/versioned
python scripts/export_verified_document_sft.py --candidates artifacts/versioned/candidates.jsonl \
  --checks artifacts/checks/results.jsonl --output artifacts/sft-data
```

导出的 `sft.jsonl` 可用于监督微调；文档池中的文本可用于构建继续预训练配方。两类产物保留共同的来源、版本与快照信息，便于追踪和筛选。

## 继续预训练

准备 UTF-8 JSONL，每行包含 `text`，可选 `id`。按任务划分训练集、代码验证集、通用文本验证集和目标领域验证集，每个文件使用相同格式：

```json
{"id":"example-1","text":"def double(x):\n    return x * 2"}
```

将 `MODEL` 替换为本地模型目录（包括 tokenizer 和模型权重）：

```bash
python scripts/pack_cpt.py --model MODEL --train train.jsonl \
  --code-validation code-validation.jsonl --wiki-validation general-validation.jsonl \
  --domain-validation domain-validation.jsonl --steps 2048 --length 512 --output artifacts/recipe

python scripts/train_lora_midtraining.py --model MODEL --tokens artifacts/recipe \
  --output artifacts/cpt --steps 2048 --length 512 --validation-blocks 64 \
  --learning-rate 1e-5 --rank 8 --target-modules qv
```

打包产物包括 token 数组、输入摘要、文档跨度和训练块来源；训练记录中包含数据配比、损失、配置与模型适配器。验证文件须各提供至少 64 个完整的 512-token 块，或调整 `--validation-blocks`。

## 监督微调

SFT 输入为 JSONL，每行包含唯一的 `query_id`、`title`、`question_text` 和 `answer_text`：

```json
{"query_id":"task-1","title":"","question_text":"Write a function that doubles a number.","answer_text":"def double(x):\n    return x * 2"}
```

```bash
python scripts/trl_community_sft.py --model MODEL --questions sft.jsonl \
  --initial-adapter artifacts/cpt/adapter --output artifacts/sft \
  --steps 370 --max-length 768 --all-source-training --min-answer-tokens 1 \
  --stream-model --format-mode completion
```

## 评测

MBPP 生成脚本读取包含题目和公开示例的 Parquet 文件，保存逐题生成结果：

```bash
python scripts/generate_mbpp_batched.py --model MODEL --adapter artifacts/sft/adapter \
  --dataset mbpp-test.parquet --output artifacts/generation --format-mode completion
```

使用隔离执行器运行测试，再对两个运行的 `results.jsonl` 做配对比较：

```bash
python scripts/evaluate_mbpp_wsl.py --samples artifacts/generation/samples.jsonl \
  --tests tests.jsonl --output artifacts/evaluation --task-label MBPP --split-label test
python scripts/compare_code_eval.py --baseline artifacts/base/results.jsonl \
  --candidate artifacts/evaluation/results.jsonl --output artifacts/comparison.json
```

执行器使用 Linux 用户、挂载、网络及 PID 命名空间与系统资源限制；运行前需准备 Linux Python 3.10、`unshare`、`setpriv` 和 `libseccomp`，在受隔离的环境中运行生成代码。测试 JSONL 使用 `task_id`、`test_setup_code` 和 `hidden_tests` 字段。

## 许可证

项目代码采用 Apache License 2.0。使用外部模型、文档或数据时遵循各自的许可证。

