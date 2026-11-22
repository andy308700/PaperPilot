# PaperPilot

基于RAGFlow的论文精读与科研辅助应用。支持PDF导入、限定论文问答、多轮追问、2～5篇比较、复现清单、研究建议及带引用的Markdown报告。

本仓库是方便学习和阅读的源码版，保留运行代码与启动脚本；测试、评测、回放脚本和本地运行数据未上传。完整开发目录中的文件均保留原样。

## 从哪里开始看

| 模块 | 入口 | 主要内容 |
| --- | --- | --- |
| 请求与接口 | [main.py](backend/app/main.py) | 上传、任务创建、SSE、查询与导出 |
| 数据实体 | [db.py](backend/app/db.py) | 论文、会话、消息、任务、报告 |
| 后台执行 | [worker.py](backend/app/worker.py) | 领取任务、解析轮询、执行与恢复 |
| 工作流 | [workflow.py](backend/app/workflow.py) | 计划、检索、覆盖检查、生成和校验 |
| 上游适配 | [ragflow.py](backend/app/ragflow.py) | RAGFlow请求和文档范围过滤 |
| 模型调用 | [llm.py](backend/app/llm.py) | JSON接口、有限重试、用量记录 |
| 引用与数值 | [numeric_guard.py](backend/app/numeric_guard.py) | 数值绑定、摘录、校验结果 |
| 界面 | [App.tsx](frontend/src/App.tsx) | 论文阅读、任务、引用与报告 |

详细解释见[项目拆解与面试手册](docs/interview-guide.md)。

## 架构与边界

```text
React + TypeScript + PDF.js
        ↓
FastAPI → SQLite业务记录 → 单逻辑worker
                              ↓
                         LangGraph工作流
                         ↙            ↘
                RAGFlow解析与检索     聊天模型API
```

RAGFlow提供解析、分块和索引检索；PaperPilot实现科研业务、任务编排、证据约束和阅读交互。Embedding在RAGFlow知识库配置，聊天模型由PaperPilot后端调用。API key只保留在本地.env，不放到前端。

## 本地运行

前提：Python 3.11～3.13、Node.js 22+，以及可访问的RAGFlow。当前适配目标为v1.0.0-rc2。

在项目根目录执行：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend/requirements.lock
.venv\Scripts\python.exe -m pip install -e backend --no-deps
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在.env配置RAGFLOW_URL、RAGFLOW_API_KEY、RAGFLOW_DATASET_ID、LLM_BASE_URL、LLM_API_KEY和LLM_MODEL。模型接口需要兼容Chat Completions与JSON object输出。

构建界面：

```powershell
cd frontend
npm ci
npm run build
cd ..
```

RAGFlow启动且8080健康接口正常后，运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/services.ps1 start
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/services.ps1 status
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/services.ps1 stop
```

访问http://localhost:5173。脚本只管理自己启动的PaperPilot进程，stop保留RAGFlow及数据。更多操作见[使用指南](docs/quickstart.md)和[部署说明](docs/deployment.md)。

## 项目状态

本地MVP于2026-11-10完成342项后端用例、10题三模式共30次开发评测，以及9个真实业务流程的范围/预算/导出检查。本源码版不包含这些测试或原始评测文件，以上为原项目历史验证记录。

工程检查通过不等于所有科研答案正确。开发集精确证据锚点覆盖不能当作Recall@8或准确率。最终人工正确率、引用语义支持率及独立保留测试尚未正式完成。

默认本地单用户、SQLite、单worker。PostgreSQL Compose配置可供参考，未作为本轮真实部署验收。扫描件、复杂公式、稀疏表格仍可能解析不完整，部分内容会明确显示未确认。复现清单不自动执行论文代码。
