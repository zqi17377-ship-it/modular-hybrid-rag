# 🔍 Modular Hybrid-RAG 智能检索增强生成系统

一个从零手写核心检索算法、架构清晰透明、**全代码深度中文注释**的生产级模块化 **RAG（Retrieval-Augmented Generation）** 工程。

- 📖 **完整技术架构与算法推导白皮书**：请参阅 [`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md)
- ⚡ **双模零门槛运行**：
  - **本地离线模式（默认）**：无需任何外部 API Key 或 GPU，开箱即用跑通“文档解析 -> 语义递归分块 -> 稠密向量化 + Okapi BM25 -> RRF 倒数秩融合 -> MMR 多样性重排 -> 带 `[1][2]` 引用角标的抽取式回答”。
  - **云端/本地大模型模式**：只需在 `.env` 或网页侧边栏填入 API Key，即刻无缝切换至 **OpenAI / DeepSeek / 通义千问 / 硅基流动 / 本地 Ollama**。

---

## ✨ 核心技术亮点

1. **多格式知识文档解析 (`loader.py`)**：原生支持 `.md`、`.txt`（含 UTF-8 / GB18030 自动编码探测容错）、`.pdf`（精确提取页码元数据）以及 `.docx`（同时提取段落与表格单元格）。
2. **中文语义感知递归分块 (`chunker.py`)**：按段落 -> 换行 -> 中英文句末标点 -> 子句的优先级递归切分，保留标点完整性并支持滑动重叠窗口（Overlap）。
3. **混合检索与重排引擎 (`retriever.py`)**：
   - **Okapi BM25 稀疏检索**：配合中英混合细粒度分词（单字 + 双字 Bigram + 三字 Trigram + 完整英文/错误码词元），确保专有名词与错误码 100% 字面命中；
   - **L2 归一化稠密向量检索 (`embedder.py` & `vector_store.py`)**：基于 NumPy 矩阵点积实现毫秒级余弦相似度搜索，支持 `chunk_id` 幂等增量去重持久化；
   - **RRF（倒数秩融合）+ MMR（最大边际相关性重排）**：稳健融合两路异构检索排名，并主动剔除相邻高度重复文本块。
4. **严格防幻觉与精确角标溯源 (`generator.py`)**：每个结论均标注 `[1]`、`[2]` 引用编号，支持一键查看对应的源文件名、页码与三路检索打分明细。
5. **智能查询同义扩展与在线三维质量评估 (`query_optimizer.py` - v2.0 新增)**：
   - 自动桥接口语提问与正式文档术语（例如问“居家办公”自动扩展 `远程办公 / WFH`，问“买书”自动扩展 `技术成长基金 / 补贴`），并支持多轮简短追问上下文继承；
   - 实时计算 **RAG Triad 三维健康度评分**（检索置信度、防幻觉忠实度、引用规范覆盖率）；
   - 支持**按源文档范围精准元数据过滤（Metadata Filtering）**与**单文档动态热移除**。
6. **企业级现代化多标签 Web 工作台 (`app.py` - v2.0 视觉升级)**：
   - 包含 **💬 智能检索问答工作台**（带命中证据词黄色高亮卡片与一键导出 `.md` 报告）、**📚 知识库与分块透视镜**（在线粘贴笔记入库与微观切片检视）、以及 **⚖️ 混合检索对比实验室**（同屏对比纯 BM25 vs RRF 混合 vs 纯稠密向量）。

---

## 🚀 快速上手指南

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 命令行（CLI）快速体验

```bash
# 1) 导入内置示例知识库（包含《分布式研发与混合检索技术规范》和《员工办公福利手册》）
python cli.py ingest --path data/sample_docs

# 2) 单次提问（自动展示带角标的回答 + Top-K 检索三路打分溯源表）
python cli.py ask "错误码 SC-ERR-409 怎么处理？"
python cli.py ask "正式员工每年有多少天带薪年假？年度技术成长基金是多少？"

# 3) 开启多轮交互式对话终端
python cli.py chat
```

### 3. 启动 Aurora 流体灵动全动态 Web 工作台（推荐）

本项目内置基于 **FastAPI + 原生动态流体极光毛玻璃（Fluid Aurora Glassmorphism）** 的高颜值单页交互中台，告别传统 Streamlit 死板灰白控件：

```bash
python web_server.py
```
启动后访问 `http://localhost:8501`（同时你依然可以通过 `streamlit run app.py` 启动备选 Streamlit 工作台）。
在浏览器打开的页面中，你可以直接拖拽上传自己的 PDF / Word / Markdown 文档、实时拖动滑块调节 `Alpha` 混合检索权重，并直观检视每次问答底层的检索分值与完整防幻觉 Prompt。

### 4. 接入 DeepSeek / OpenAI 等大模型（可选）

将 `.env.example` 复制为 `.env` 并填写配置（以 DeepSeek 为例）：

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_LLM_MODEL=deepseek-chat
```

### 5. 运行自动化单元测试

```bash
pytest -v
```

---

## 🗂️ 分步研发提交记录（Git Milestones）

本仓库严格按模块化工程生命周期分 5 步构建并提交：
1. **Step 1 (`docs`)**：工程初始化与完整技术架构文档 [`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md)
2. **Step 2 (`feat`)**：核心数据模型、多格式文档加载器（TXT/MD/PDF/DOCX）与中文语义递归分块器
3. **Step 3 (`feat`)**：双模向量化引擎、持久化向量存储库与 `BM25 + Dense + RRF + MMR` 混合检索引擎
4. **Step 4 (`feat`)**：防幻觉提示词构建器、双模回答生成器与 `RAGPipeline` 核心编排层
5. **Step 5 (`feat & test`)**：Rich 终端 CLI、Streamlit 可视化 Web 工作台与 Pytest 自动化测试套件
6. **Step 6 (`feat(v2.0)`)**：智能同义查询扩展器、RAG Triad 在线三维防幻觉评分、元数据范围过滤与现代化三标签页高颜值 UI 工作台
