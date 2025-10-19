# RAG 检索项目

## 安装与运行

```bash
pip install -r requirements.txt
```

- 服务版（带前端与 API）
```bash
python run_api.py
# 前端: http://localhost:8000/
# 文档: http://localhost:8000/docs
```


## 环境变量
- LLM_PROVIDER: mock | openai（默认 mock）
- OPENAI_API_KEY: 使用 OpenAI 时必须
- OPENAI_MODEL: 默认为 gpt-4o-mini

Windows PowerShell 示例：
```powershell
$env:LLM_PROVIDER='openai'; $env:OPENAI_API_KEY='sk-xxx'
python run_api.py
```

## 主要接口
- POST /ingest：上传 txt/pdf/docx，服务端清洗→分段→建索引
- POST /search：Body { query, k=5, offset=0 }，返回相似 chunk 与索引
- POST /answer：Body { query, k=5, offset=0 }，返回回答与使用的上下文索引

## 模块说明
- data_loader.py：加载 TXT/PDF/DOCX
- data_cleaner.py：文本去噪与去重
- chunker.py：句子/段落/递归分块（带重叠）
- vector_store.py：向量检索（内存 TF-IDF + 占位符）
- prompt_templates.py：Prompt 模板
- llm.py：LLM 适配（Mock/OpenAI）
- api.py：FastAPI 接口 /ingest /search /answer
- static/index.html：简易前端页面

## 说明
- PDF 解析需 PyPDF2，DOCX 解析需 python-docx（均已在 requirements.txt）
- 分页通过 offset + k 控制；日志已开启基础 INFO 级别
