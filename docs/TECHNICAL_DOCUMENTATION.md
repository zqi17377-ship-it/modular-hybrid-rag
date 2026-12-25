# Modular Hybrid-RAG 技术架构与实现白皮书

> **项目定位**：一个从零手写核心算法、结构清晰、全中文深度注释的生产级模块化检索增强生成（Retrieval-Augmented Generation, RAG）系统。既支持**零外部 API 依赖的本地离线运行**，也支持无缝切换至 **OpenAI / DeepSeek / 通义千问 / Ollama** 等大模型接口。

---

## 一、 为什么需要 RAG 以及为什么采用混合检索？

大语言模型（LLM）在实际落地时面临三大痛点：
1. **幻觉问题（Hallucination）**：在缺乏事实依据时容易编造看似合理的错误答案。
2. **知识滞后与私有数据隔离**：预训练模型无法获知企业的私有文档（PDF、Word、Markdown 技术手册）以及训练截止日后的新知识。
3. **答案不可溯源**：纯生成回答无法给出具体的原文出处（文件名、页码、段落编号）。

此外，传统单一向量检索（Naive Dense RAG）在中文场景下存在明显短板：
- **稠密向量检索（Dense Retrieval）** 擅长捕捉语义相似性（例如“怎么退货”匹配“售后服务流程”），但对**专有名词、错误码、精确型号、缩写词**（例如 `ERR_CONNECTION_409`、`RRF-60`）不够敏感。
- **稀疏关键词检索（BM25 Sparse Retrieval）** 擅长精确词项匹配与罕见词加权，但缺乏同义语义泛化能力。

因此，本工程采用 **BM25 + 稠密向量检索 + RRF（倒数秩融合）+ MMR（最大边际相关性重排）** 的现代混合 RAG 架构，兼顾**语义理解精度**、**专有名词召回率**与**上下文多样性**。

---

## 二、 系统总体架构设计

### 2.1 全链路数据流向图

```mermaid
flowchart TD
    subgraph 离线与增量索引流水线 ["1. 知识入库流水线 (Indexing Pipeline)"]
        A["多源文档输入<br/>(.md / .txt / .pdf / .docx)"] --> B["DocumentLoader<br/>统一解析与页码元数据提取"]
        B --> C["RecursiveTextSplitter<br/>中文语义边界感知递归分块"]
        C --> D1["DenseEmbedder<br/>稠密语义向量化 (L2 归一化)"]
        C --> D2["BM25Index<br/>中英混合分词与倒排词频统计"]
        D1 --> E["PersistentHybridStore<br/>本地持久化索引库 (JSON + NumPy .npz)"]
        D2 --> E
    end

    subgraph 在线检索与问答流水线 ["2. 检索增强生成流水线 (Query & Generation Pipeline)"]
        Q["用户自然语言提问 (Query)"] --> Q1["查询向量化"]
        Q --> Q2["查询中英混合分词"]
        Q1 --> R1["余弦相似度检索<br/>(Dense Top-N)"]
        Q2 --> R2["Okapi BM25 评分检索<br/>(Sparse Top-N)"]
        E --> R1
        E --> R2
        R1 --> F["RRF 倒数秩融合<br/>(Reciprocal Rank Fusion)"]
        R2 --> F
        F --> M["MMR 多样性重排序<br/>(Maximal Marginal Relevance)"]
        M --> P["PromptBuilder<br/>防幻觉提示词组装 + 编号引用注入"]
        P --> L["LLMGenerator<br/>OpenAI 兼容接口 / 本地抽取式合成引擎"]
        L --> ANS["带精确角标引用的回答 [1][2]<br/>+ 检索分值与原文溯源卡片"]
    end
```

### 2.2 目录与模块划分

```text
RAG/
├── docs/
│   └── TECHNICAL_DOCUMENTATION.md   # 完整技术架构与算法原理文档（本文档）
├── data/
│   └── sample_docs/                 # 内置示例知识库文档（涵盖架构规范、运维手册等）
├── src/
│   └── rag_system/
│       ├── __init__.py              # 包导出声明
│       ├── config.py                # 全局配置中心（环境变量加载与类型校验）
│       ├── models.py                # 核心数据结构定义（Document, Chunk, SearchResult, RAGResponse）
│       ├── loader.py                # 多格式文档加载器（支持 TXT/MD/PDF/DOCX 与编码自动容错）
│       ├── chunker.py               # 语义感知递归文本分块器（支持中英文标点优先级与滑动重叠窗口）
│       ├── embedder.py              # 双模向量化引擎（本地 Char+Word N-gram TF-IDF/SVD 稠密向量 & OpenAI API）
│       ├── vector_store.py          # 持久化向量与元数据存储引擎（NumPy 矩阵加速 + 增量去重）
│       ├── retriever.py             # Okapi BM25 检索引擎 + RRF 倒数秩融合 + MMR 多样性重排器
│       ├── generator.py             # 提示词模板构建器 + 双模生成器（OpenAI 兼容大模型 & 本地抽取式问答）
│       ├── query_optimizer.py       # 查询理解与同义词扩展器 + RAG Triad 在线三维防幻觉质量评估器 (v2.0 新增)
│       └── pipeline.py              # 门面编排层（统一封装入库、单文档热删除、过滤检索、多轮问答与质量打分）
├── tests/
│   └── test_rag_pipeline.py         # 覆盖全模块的 Pytest 自动化单元测试套件
├── app.py                           # Streamlit 可视化交互工作台（知识库上传、混合权重调节、引用高亮展示）
├── cli.py                           # Rich 终端命令行交互工具（一键建库、单次提问、交互式对话）
├── requirements.txt                 # Python 依赖清单
├── .env.example                     # 环境变量配置示例
└── README.md                        # 快速上手指南与分步演进说明
```

---

## 三、 核心模块算法与工程细节详解

### 3.1 多格式文档加载模块 (`loader.py`)
- **设计目标**：屏蔽底层不同文件格式的解析差异，统一输出携带丰富元数据（`source` 文件路径、`file_name`、`file_type`、`page` 页码、字符长度）的 `Document` 对象。
- **关键实现细节**：
  - **TXT / Markdown**：采用 `utf-8` -> `utf-8-sig` -> `gb18030` 级联解码回退机制，彻底避免 Windows 中文环境下常见的 `UnicodeDecodeError`。
  - **PDF 文档**：基于 `PyMuPDF (fitz)` 按页提取文本并保留精确页码 `page_number`，方便最终回答精确引用到“第 X 页”。
  - **Word 文档 (.docx)**：基于 `python-docx` 遍历段落与表格单元格，保证技术文档中的表格知识不丢失。

### 3.2 中文感知递归分块模块 (`chunker.py`)
- **设计痛点**：固定长度硬切分（Hard Slicing）常把一句话甚至一个核心术语劈成两半，导致上下文语义断裂。
- **算法策略**：采用**多级分隔符递归切分 + 滑动重叠窗口（Overlap）**策略。
  - 分隔符优先级从粗到细依次为：
    1. `\n\n`（段落/章节边界）
    2. `\n`（换行边界）
    3. `。` / `！` / `？` / `；`（中文完整句末标点）
    4. `. ` / `! ` / `? ` / `; `（英文句末标点）
    5. `，` / `, ` / ` `（子句与空格边界）
    6. 单字符兜底切分
  - **滑动重叠（`chunk_overlap`）**：相邻文本块之间保留约 15%~20% 的重叠上下文（例如 `chunk_size=400, chunk_overlap=80`），确保跨段落边界的关键因果逻辑不会在切分处丢失。
  - **确定性 ID 生成**：基于 `文件路径 + 块序号 + 内容 SHA256 前缀` 生成唯一 `chunk_id`，天然支持重复入库时的幂等去重。

### 3.3 双模稠密向量化模块 (`embedder.py`)
为了保证项目在**无显卡、无外网、无付费 API Key** 的环境下依然具备高质量中文语义检索能力，同时支持生产环境无缝接入商用 Embedding API，系统抽象了 `BaseEmbedder` 接口并提供两种实现：

1. **`LocalSubwordEmbedder`（本地零依赖稠密向量引擎）**：
   - 利用 `scikit-learn` 的字符级与词级混合 N-gram（Character 2~4 gram + Word unigram/bigram）结合亚线性 TF-IDF 加权与哈希/L2 归一化投影，将任意中英文文本映射到固定维度（如 512 维）的单位超球面稠密向量空间。
   - 无需下载数百 MB 的外部权重即可对中文近义表述、词根重叠与短语结构产生高区分度的余弦相似度。
2. **`OpenAICompatibleEmbedder`（云端/本地大模型向量接口）**：
   - 基于 `httpx` 原生调用 `/embeddings` 标准端点，内置分批请求（Batching）与超时重试，兼容 OpenAI `text-embedding-3-small`、硅基流动 `BAAI/bge-m3`、阿里 `text-embedding-v3` 及本地 Ollama。

所有输出向量统一执行 **L2 归一化**：
$$\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2 + \epsilon}$$
归一化后，向量间的**余弦相似度（Cosine Similarity）**等价于高速矩阵内积（Dot Product），利用 NumPy BLAS 向量化指令可在毫秒级完成上万条文本块的检索。

### 3.4 混合检索、RRF 融合与 MMR 重排 (`retriever.py`)

#### (1) 中英混合分词与 Okapi BM25
针对无第三方分词库依赖的轻量级高召回需求，我们实现了**中英混合细粒度分词器**：
- 英文与数字序列按完整词元（Token）切分并统一小写化（完整保留如 `bm25`、`python3`、`err_404` 等技术标识符）；
- 中文连续汉字既提取单字特征，又构建相邻双字词（Bigram，如“混合检索” -> `["混", "合", "检", "索", "混合", "合检", "检索"]`），无需庞大词典即可高准确率命中中文复合词。

在此之上运行经典的 **Okapi BM25** 算法：
$$\text{BM25}(Q, D) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
其中默认超参数 $k_1 = 1.5$（控制词频饱和度），$b = 0.75$（控制文档长度归一化惩罚），并采用平滑正值 IDF 公式防止高频词出现负权重：
$$\text{IDF}(t) = \ln \left( 1 + \frac{N - n(t) + 0.5}{n(t) + 0.5} \right)$$

#### (2) 倒数秩融合（Reciprocal Rank Fusion, RRF）
由于余弦相似度（范围 $[-1, 1]$）与 BM25 分数（范围 $[0, +\infty)$）量纲完全不同，直接线性相加极易因极端高分词项导致权重失衡。本系统采用工业界标准的加权 **RRF 算法**按排名融合两路结果：
$$\text{Score}_{\text{RRF}}(d) = \alpha \cdot \frac{1}{k + \text{rank}_{\text{dense}}(d)} + (1 - \alpha) \cdot \frac{1}{k + \text{rank}_{\text{bm25}}(d)}$$
- 平滑常数 $k = 60$；
- 混合权重 $\alpha \in [0, 1]$：当 $\alpha = 1.0$ 时退化为纯向量语义检索；当 $\alpha = 0.0$ 时退化为纯 BM25 关键词检索；默认 $\alpha = 0.6$ 兼顾语义与精确词匹配。

#### (3) 最大边际相关性重排（Maximal Marginal Relevance, MMR）
如果同一篇文档相邻的几个分块内容高度重复，普通 Top-K 会把几乎相同的文本塞满上下文窗口，挤占其他互补信息。系统在 RRF 候选集上引入 **MMR 算法**迭代挑选最终的 Top-K 文档块：
$$\text{MMR} = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}(d_i, Q) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j) \right]$$
既保证入选片段与问题高度相关，又主动抑制已选片段之间的冗余重复。

### 3.5 防幻觉提示词构建与可溯源生成 (`generator.py`)
- **严格约束提示词工程（Grounded Prompting）**：
  - 将检索到的 Top-K 文本块格式化为带显式编号与来源元数据的上下文片段（如 `[参考资料 1 | 来源: architecture.md]`）。
  - 明确指示模型**仅依据提供的参考资料作答**，并在引用事实的句末标注对应的角标 `[1]`、`[2]`；若参考资料中不含答案，必须诚实告知“现有知识库中未找到相关信息”，严禁凭空编造。
- **双模容灾与离线体验**：
  - **OpenAI 兼容模式**：支持接入任意兼容 OpenAI Chat Completions 协议的模型（DeepSeek-V3/R1、Qwen-Plus、GPT-4o、本地 Ollama 模型等），并支持多轮对话历史上下文传入。
  - **本地抽取式智能合成模式（Local Extractive Synthesizer）**：当未配置 API Key 时，系统自动对召回文本块中的所有句子按查询词覆盖度、语义匹配度与位置权重打分，抽取最核心的证据句组装成条理清晰、带完整 `[1][2]` 引用角标的中文回答，做到**零配置即可端到端跑通并验证整个 RAG 闭环**。

---

## 四、 分阶段研发与 Git 提交路线图

为保证工程演进清晰可追溯，整个代码库按照以下 5 个里程碑阶段分步构建并推送至 GitHub：

| 阶段 | 提交主题 | 核心交付物 |
| :--- | :--- | :--- |
| **Step 1** | 工程初始化与完整技术架构文档 | `.gitignore`、`.env.example`、`requirements.txt`、`docs/TECHNICAL_DOCUMENTATION.md` |
| **Step 2** | 核心数据模型、多格式文档加载与递归分块 | `config.py`、`models.py`、`loader.py`、`chunker.py` 及内置示例知识库 `data/sample_docs/` |
| **Step 3** | 双模向量化引擎、持久化存储与混合检索重排 | `embedder.py`、`vector_store.py`、`retriever.py`（BM25 + Dense + RRF + MMR） |
| **Step 4** | 提示词工程、双模生成器与 RAG 核心编排管道 | `generator.py`、`pipeline.py`、`__init__.py` |
| **Step 5** | CLI 命令行、Streamlit 可视化界面与自动化测试 | `cli.py`、`app.py`、`tests/test_rag_pipeline.py`、`README.md` |
| **Step 6 (v2.0)** | 智能查询扩展、在线 RAG Triad 质量评估与现代多标签工作台 UI | `query_optimizer.py`、单文档热删除与元数据过滤、三路检索对比实验室与关键词高亮 UI |

---

## 五、 调优建议与扩展方向

1. **分块大小（Chunk Size）调优**：
   - 规章制度、FAQ 问答库建议设为 `250 ~ 400` 字符，提高定位精准度；
   - 长篇技术设计报告建议设为 `500 ~ 800` 字符、重叠 `100` 字符，保留更完整的上下文推理链条。
2. **混合权重（Hybrid Alpha）调优**：
   - 当用户经常查询接口名、单号、人名、报错代码时，建议将 `HYBRID_ALPHA` 调低至 `0.3 ~ 0.4`（增强 BM25 权重）；
   - 当用户提问偏向概念解释、归纳总结时，建议将 `HYBRID_ALPHA` 调高至 `0.7 ~ 0.8`（增强稠密语义权重）。
3. **后续进阶扩展**：
   - 可在 MMR 之后挂载 Cross-Encoder 重排模型（如 `BAAI/bge-reranker-v2-m3`）进一步提升 Top-3 排序准确率；
   - 可在查询入口增加 Query Rewriting（多路查询改写 / HyDE 假设性文档嵌入）以应对口语化模糊提问。
