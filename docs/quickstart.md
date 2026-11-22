# 本地MVP使用指南

当前推荐方式：RAGFlow在Docker中运行，PaperPilot在Windows运行，业务数据使用SQLite。项目目录为`F:\top internet giants going\PaperPilot`。

## 日常启动

先打开Docker Desktop，确认RAGFlow已运行。浏览器访问`http://localhost:8080/api/v1/system/healthz`应返回`status: ok`。然后在项目根目录执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\services.ps1 start
```

打开[阅读工作台](http://localhost:5173)。脚本启动API、一个逻辑worker和前端生产预览；重复运行不会重复创建worker。当前已经完成生产构建；修改前端后需先到`frontend`目录运行`npm run build`再重启服务。

脚本只管理自己启动的进程。如果端口被手工启动的服务占用，会明确报错；先关闭对应终端中的旧服务，再运行脚本。不要同时用本地启动脚本和PaperPilot自身的Compose启动另一套API/worker。

## 查看和关闭

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\services.ps1 status
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\services.ps1 stop
```

关闭会核对进程身份并结束其子进程，保留论文、报告与数据库。Windows虚拟环境启动器可能显示父子两个Python进程，这仍可能是一个逻辑worker；不要仅按进程数判断有两个工作实例。

这条关闭命令保留RAGFlow和Docker。需要关闭RAGFlow时，在其目录执行：

```powershell
Set-Location 'F:\top internet giants going\RAGFlow\docker'
docker compose -f docker-compose.yml stop
```

下一次在同目录执行`docker compose -f docker-compose.yml up -d`，等待健康检查通过，再启动PaperPilot。关闭日常服务用`stop`，无需删除数据卷。

## 第一次安装或迁移

1. 按[README](../README.md)安装后端锁定依赖和前端依赖，执行前端构建。
2. `.env`不存在时才从`.env.example`复制，保留已有模型密钥。配置RAGFlow地址、API key、真实知识库ID，以及聊天模型地址、密钥与模型名；本轮实测聊天模型为`deepseek-flash`。
3. Embedding在RAGFlow知识库配置；本机已使用Qwen Embedding。Reranker为可选项，不能把未配置的重排序当作实测能力。
4. 创建新知识库或换Embedding后重新导入论文；旧`data/paper-map.json`不能直接用来指向另一套RAGFlow文档。

密钥只由后端读取。日常本地数据为`data/paperpilot.db`和`data/papers/`；RAGFlow的解析索引在其Docker数据卷中。迁移前关闭PaperPilot并备份这些数据及原环境配置，原始论文和解析索引需要保持对应。

## 演示操作

导入PDF后等待“已就绪”；选择论文提问，点击引用按钮查看片段；有可靠页码时会切换到对应PDF页。选择两篇论文运行对比，结果在“科研任务”和“阅读报告”中持久保存。Markdown按钮下载包含原文证据的报告。

默认中文回答、以文字型英文论文为主。复杂公式和稀疏表格可能显示未确认；报告中的“原文事实”仍需结合引用核对。当前为本地单用户应用，没有团队权限体系，服务绑定本机地址。

## 排错

| 现象 | 操作 |
| --- | --- |
| RAGFlow未连接 | 检查Docker Desktop、RAGFlow容器及8080健康接口 |
| 界面无法打开 | 运行status，查看`data/logs/web.err.log`；确认已构建frontend/dist |
| 任务一直排队 | 确认worker运行；避免只启动API |
| 模型HTTP 500/503 | 查看任务错误，等待提供商恢复后重新提交；不要因此修改论文证据 |
| 修改模型配置未生效 | 关闭并重启PaperPilot；API和worker都需重新加载配置 |
| 引用没有页码 | 仍可核对原文片段；不会自动生成未经确认的页码 |

API与worker日志位于`data/logs/`。展示或反馈日志前检查敏感内容；不要提交`.env`。
