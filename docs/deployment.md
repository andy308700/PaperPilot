# 部署与接口兼容性检查

本机当前 RAGFlow 目录为 `F:\top internet giants going\RAGFlow`，部署目录是其 `docker` 子目录。当前采用 RAGFlow 在 Docker、PaperPilot 在 Windows 虚拟环境中运行的方式，RAGFlow Web 端口为 8080。

## 1. 启动固定版本 RAGFlow

Windows 使用 WSL2 + Docker Desktop，开启 Linux 容器。按 [官方快速开始](https://ragflow.io/docs) 检查资源、Docker 版本和 Elasticsearch 的 `vm.max_map_count`。当前集成目标为 Linux x86-64。

在 WSL2 终端，选择与 PaperPilot 分离的目录：

```bash
git clone --branch v1.0.0-rc2 --depth 1 https://github.com/infiniflow/ragflow.git ragflow-v1.0.0-rc2
cd ragflow-v1.0.0-rc2/docker
# 编辑 .env：保持 RAGFLOW_IMAGE=infiniflow/ragflow:v1.0.0-rc2
# 如需避让本地 80 端口，将 SVR_WEB_HTTP_PORT 设为 8080。
docker compose -f docker-compose.yml up -d
curl -f http://localhost:8080/api/v1/system/healthz
```

保留这套官方 Compose 自带的依赖版本，不使用 main 分支或 nightly 镜像。2026-10-23 已完成本机 RAGFlow 部署与单篇真实服务验证，详细结果见 README.md。

## 2. 模型与知识库

1. 在 RAGFlow 页面登录，配置聊天、Embedding 服务和可选 Reranker。
2. 新建知识库，选择内置解析器（general），不要选择自定义 ingestion pipeline。本适配层调用内置分块解析接口。
3. 生成 API key，填写本仓库 `.env`。API key 仅放服务端。
4. 将知识库 ID 填入 `RAGFLOW_DATASET_ID`。Embedding 使用该知识库选择的模型；切换 Embedding 时新建知识库并重新索引。
5. 也可运行 `python scripts/ragflow_setup.py create-dataset --name "PaperPilot Papers"`，设置了 `RAGFLOW_EMBEDDING_MODEL` 时一并传入其模型 ID。
6. 配置独立的 `LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL`。该模型用于问题改写、结构化提取与报告生成。

容器内访问宿主 RAGFlow 时用 `http://host.docker.internal:8080`；本地 Python 开发用 `http://localhost:8080`。两套模式不要共用指向不同地址的 `.env` 而不修改。

## 3. 固定接口契约

适配层使用：

- `POST /api/v1/datasets`：`parse_type=1`、`parser_id=general`。
- `POST /api/v1/datasets/{id}/documents`：multipart 字段 `file`。
- `POST /api/v1/datasets/{id}/chunks`：`document_ids` 启动内置解析。
- `GET /api/v1/datasets/{id}/documents?id=...`：读取 `data.docs` 中的状态，适配层将 Go 的 `ingestion_status` 统一为内部解析状态，并兼容旧版 `run`。
- `POST /api/v1/retrieval`：`dataset_ids` 与非空 `document_ids`，候选 30、返回 8、可选 `rerank_id`。

同时检查 HTTP 状态与业务 `code=0`，不依赖错误消息文本。返回片段再次按 `document_id` 过滤。若真实版本契约与这里不同，修复适配层并补回归测试，不改业务服务拼接上游请求。

## 4. 真实服务验收

启动 API 与 worker，执行：

```powershell
python scripts/smoke.py data/corpus/attention.pdf
python scripts/ragflow_setup.py smoke --document <RAGFlow文档ID>
```

验收上传 → 解析完成 → 指定论文检索 → 结构化报告 → 引用归属 → Markdown 完全一致。取三处真实 PDF 引用核对 `positions` 页码原点与边界，记录结果后才开启位置跳转。默认保持页码未验证，不将业务配置里的版本字符串当作服务版本自动证明。

失败检查顺序：健康接口 → 模型服务 → API key 权限 → 知识库 / 文档映射 → 解析日志 → 召回片段 → LLM JSON 格式。具体错误在任务页展示；敏感上游消息不会直接返回客户端。

## 5. 持久化与升级

Compose 的 `postgres-data` 保存业务记录，`paper-data` 保存原始 PDF。RAGFlow 自己的解析、索引数据由其官方 Compose volumes 管理。备份时三者一起保留，不能只复制 PDF。

当前仅支持单 worker。解析启动后任务进入 waiting 状态，定时检查上游进度，在检查之间让出 worker 处理其他论文和问答。普通进程中断后启动 worker 会把遗留 running 任务标失败、释放会话；queued / waiting 任务仍会继续。不要运行多个会主动恢复其他 worker 任务的实例。

升级先备份数据库与数据卷，在新环境运行契约测试和真实 PDF 冒烟，再切换版本。不要对现有数据目录执行破坏性重建。
