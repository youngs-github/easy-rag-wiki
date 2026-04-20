# RAG-Wiki：中文百科智能问答系统

基于 RAG（检索增强生成）架构的中文维基百科问答系统，支持混合检索、查询改写、Cross-Encoder 重排序、语音合成与自动化质量评估。

## 功能特性

- **混合检索**：密集向量（BGE-base-zh-v1.5）+ 稀疏向量双路召回，加权融合
- **查询改写**：错别字纠错、查询扩展、HyDE 预测性回答
- **Cross-Encoder 重排序**：bge-reranker-v2-m3 精排，自适应阈值过滤
- **LLM 分层调用**：本地模型（Ollama）处理改写/精简，远程模型生成最终回答
- **语音合成**：MiniMax T2V 接口，支持多种音色
- **三阶段数据流水线**：分块缓存 → 向量化缓存 → Milvus 入库，支持断点续跑
- **自动化评估**：9 维指标体系（忠实度、相关性、完整性、命中率、MRR、NDCG 等）
- **繁简统一**：全链路繁体→简体转换，消除检索噪声

## 快速开始

### 环境准备

```bash
# 1. 安装 Python 依赖
pip install -r requirements.txt

# 2. 启动 Milvus 向量数据库
cd docker && docker-compose up -d

# 3. 启动 Ollama 并拉取模型
ollama pull quentinz/bge-base-zh-v1.5
ollama pull qwen2.5:3b

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 LLM API 密钥等配置
```

### 数据准备

下载中文维基百科 XML dump（约 2.8GB）：

```
https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2
```

下载后放到 `data/raw/` 目录，然后解析：

```bash
# 解析 XML 并按领域分类提取
python scripts/parse_wiki_xml.py
```

解析完成后会在 `data/raw/extracted/` 下生成按领域分类的文本文件。

### 数据入库

```bash
# 阶段1：原始数据 → 清洗分块 → JSONL
python scripts/process_chunks.py --domain 自然科学

# 阶段2：JSONL → 向量化 → 缓存
python scripts/import_data.py vectorize --domain 自然科学

# 阶段3：缓存 → Milvus 入库
python scripts/import_data.py load --domain 自然科学
```

### 运行服务

```bash
# 交互式问答
python main.py

# 单次查询
python main.py -q "量子纠缠的基本原理是什么？"

# HTTP API 服务（端口 8000）
python main.py --serve
```

## API 接口

### POST /query

```json
{
  "query": "量子纠缠的基本原理是什么？",
  "top_k": 5,
  "enable_t2v": false,
  "enable_sparse": true
}
```

响应：

```json
{
  "query": "量子纠缠的基本原理是什么？",
  "corrected_query": "量子纠缠的基本原理是什么？",
  "answer": "...",
  "results": [...],
  "audio_path": null
}
```

### POST /t2v

```json
{
  "text": "要合成的文本内容"
}
```

## 项目结构

```
rag-wiki/
├── config/              # 配置管理
├── data/                # 数据目录
│   ├── raw/             #   原始维基数据
│   ├── processed/       #   分块 JSONL 缓存
│   ├── embeddings/      #   向量化缓存
│   └── audio/           #   语音合成输出
├── data_pipeline/       # 数据处理管道
│   ├── wiki_loader.py   #   维基数据加载
│   └── chunk_processor.py #  文本分块与清洗
├── docker/              # 基础设施
├── embeddings/          # 向量嵌入
│   ├── text_embedding.py  # 密集向量（768维）
│   └── sparse_embedding.py # 稀疏向量
├── evaluation/          # 评估系统
│   └── rag_evaluator.py #   9维指标评估器
├── llm/                 # LLM 管理
├── rag/                 # RAG 引擎核心
│   ├── rag_engine.py    #   查询主流程编排
│   ├── milvus_store.py  #   向量数据库接口
│   ├── query_rewriter.py #  查询改写
│   └── reranker.py      #   重排序器
├── scripts/             # 工具脚本
│   ├── process_chunks.py     # 阶段1：分块
│   ├── import_data.py        # 阶段2-3：向量化+入库
│   ├── generate_eval_samples.py # 生成评估用例
│   └── run_eval.py           # 运行评估
├── utils/               # 工具模块
│   ├── normalize.py     #   繁简转换
│   └── tts_engine.py    #   语音合成
├── main.py              # 应用入口
├── .env.example         # 环境变量模板
└── requirements.txt     # Python 依赖
```

## 核心配置

| 配置项                   | 默认值                    | 说明             |
| ------------------------ | ------------------------- | ---------------- |
| `MILVUS_HOST`            | localhost                 | Milvus 地址      |
| `MILVUS_PORT`            | 19530                     | Milvus 端口      |
| `EMBEDDING_MODEL`        | quentinz/bge-base-zh-v1.5 | 嵌入模型         |
| `EMBEDDING_DIM`          | 768                       | 向量维度         |
| `USE_REMOTE_LLM`         | true                      | 是否使用远程 LLM |
| `LOCAL_LLM_MODEL`        | qwen2.5:3b                | 本地模型         |
| `CROSS_ENCODER_MODEL`    | BAAI/bge-reranker-v2-m3   | 重排序模型       |
| `VECTOR_RETRIEVAL_COUNT` | 20                        | 检索候选数量     |
| `SPARSE_WEIGHT`          | 0.4                       | 稀疏向量权重     |
| `VECTOR_WEIGHT`          | 0.6                       | 密集向量权重     |
| `ENABLE_T2V`             | false                     | 语音合成开关     |

完整配置见 [.env.example](.env.example)。

## 评估体系

```bash
# 生成评估用例（每领域采样文档，LLM 生成问答对）
python scripts/generate_eval_samples.py --per-domain 34 --domains 自然科学

# 运行评估
python scripts/run_eval.py
```

评估指标（9维）与基线结果（102个自然科学样本，本地 qwen2.5:3b 评估）：

| 类别     | 指标               | 说明                   | 基线得分 |
| -------- | ------------------ | ---------------------- | -------- |
| 生成质量 | Faithfulness       | 回答忠实于检索上下文   | 0.91     |
| 生成质量 | Relevance          | 回答与问题的相关性     | 0.93     |
| 生成质量 | Completeness       | 覆盖标准答案的完整度   | 0.85     |
| 生成质量 | Conciseness        | 回答简洁无冗余         | 0.85     |
| 检索质量 | Hit Rate           | 期望文档是否被检索到   | 0.99     |
| 检索质量 | MRR                | 首个正确结果的排名倒数 | 0.98     |
| 检索质量 | NDCG               | 归一化折损累计增益     | 0.98     |
| 检索质量 | Context Recall     | 标准答案信息的召回率   | 0.91     |
| 检索质量 | Retrieval Accuracy | 检索内容与答案的F3精度 | 0.80     |

> 综合得分 0.92（Faithfulness + Relevance + Context Recall 均值），平均延迟 15s/样本。

## 技术栈

- **向量数据库**: Milvus 2.4+（IVF_FLAT + SPARSE_INVERTED_INDEX）
- **嵌入模型**: BGE-base-zh-v1.5（Ollama 部署，768维）
- **重排序**: BAAI/bge-reranker-v2-m3（Cross-Encoder）
- **LLM**: 远程 OpenAI 兼容接口 + 本地 Ollama
- **语音合成**: MiniMax T2V API
- **文本处理**: OpenCC 繁简转换

## 许可证

[MIT](LICENSE)
