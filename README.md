# LightRAG

基于 LlamaIndex 实现的 [LightRAG](https://arxiv.org/abs/2410.05779) 知识图谱 RAG 管道，代码结构参考同目录下的 `graphrag` 项目。

## 特性

- **完整 Pipeline**：文档加载 → 分块 → 实体/关系提取 → **LLM 合并** → **同义去重** → 关键词生成 → 图谱索引 → Embedding 缓存 → 持久化
- **双级检索**：Local（实体级）+ Global（关系级）+ Hybrid / Mix / Naive 五种查询模式
- **结构化日志**：每步写入 JSONL，可用 `python main.py logs` 查询

## 环境

```bash
conda activate llm
pip install -r requirements.txt
```

API Key 配置（三选一）：
- `openai_key.txt`（已从 graphrag 复制）
- `.env` 中的 `OPENAI_API_KEY`
- 环境变量 `OPENAI_API_KEY`

## 使用

```bash
# 查看 Pipeline 步骤
python main.py steps

# 构建索引（默认读取 data/ 目录）
python main.py build

# 查询（默认 hybrid 模式）
python main.py query "What products does NovaMind Labs offer?"

# 指定查询模式
python main.py query "What are the main themes across all documents?" --mode global
python main.py query "Who is the CEO?" --mode local
python main.py query "Summarize cybersecurity incidents" --mode mix
python main.py query "What is GraphRAG?" --mode naive

# 查看日志
python main.py logs --step chunking
python main.py logs --step query --event hybrid_retrieval

# 可视化知识图谱
python main.py visualize
python main.py visualize --format png --color-by component
```

## 目录结构

```
lightrag/
├── main.py              # CLI 入口
├── config.yaml          # 配置
├── data/                # 源文档
├── logs/                # JSONL 日志
├── output/              # 索引与图谱产物
│   └── viz/             # 知识图谱可视化 HTML/PNG
└── src/
    ├── pipeline.py      # Pipeline 编排
    ├── logger.py        # 结构化日志
    ├── config.py        # 配置加载
    ├── extractors/      # 实体/关系提取
    ├── merge/           # 实体/关系合并 + 关键词生成
    ├── stores/          # 图谱存储
    ├── query_engine/    # 五种查询模式
    └── visualization/   # 实体/关系图可视化
```

## LightRAG vs GraphRAG

| 特性 | LightRAG | GraphRAG |
|------|----------|----------|
| 社区检测 | 无 | Leiden 层次聚类 |
| 检索方式 | 双级关键词（实体+关系） | Local（实体邻域）+ Global（社区摘要 Map-Reduce） |
| 查询模式 | naive/local/global/hybrid/mix | local/global/auto |
| 增量合并 | 实体/关系 LLM 合并（先于 dedup）+ 同义实体 Embedding 去重 | 实体 Embedding 去重 |
| 查询默认模式 | mix（图谱 + 向量） | hybrid / auto |
