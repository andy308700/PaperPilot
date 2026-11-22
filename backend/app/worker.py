"""One durable worker per installation: python -m app.worker. API runs separately."""
import logging
import time

from sqlalchemy import select, update

from .config import Settings, get_settings
from .db import Conversation, Database, Message, Paper, Report, Task
from .llm import LLMClient
from .ragflow import RagflowClient, UpstreamError
from .workflow import ResearchRunner, WorkflowError, paper_data
from .conversation_history import scoped_history

log = logging.getLogger("paperpilot.worker")


def safe_error(exc: Exception) -> str:
    if isinstance(exc, (UpstreamError, WorkflowError)):
        return str(exc)
    return f"任务失败 ({type(exc).__name__})；请检查服务端配置和文档格式后重试"


class Worker:
    def __init__(self, settings: Settings, db: Database, rag_factory=RagflowClient, llm_factory=LLMClient):
        self.s, self.db = settings, db
        self.rag_factory, self.llm_factory = rag_factory, llm_factory

    def recover(self):
        # Single-worker deployment. Running work is not replayed blindly after a crash.
        with self.db.session() as session:
            for task in session.scalars(select(Task).where(Task.status == "running")):
                task.status, task.error = "failed", "后台进程曾中断，请手动重试任务"
                if task.kind == "ingest":
                    paper = session.get(Paper, task.request["paper_id"])
                    if paper:
                        paper.status, paper.error = "failed", task.error
                conversation = session.get(Conversation, task.request.get("conversation_id", ""))
                if conversation:
                    conversation.busy = False
            session.commit()

    def progress(self, task_id: str, event: dict):
        with self.db.session() as session:
            task = session.get(Task, task_id)
            task.trace = [*task.trace, event]
            task.progress = event["node"]
            session.commit()

    def ingest(self, task_id: str, request: dict, rag):
        with self.db.session() as session:
            paper = session.get(Paper, request["paper_id"])
            dataset = paper.dataset_id or self.s.ragflow_dataset_id
            if not self.s.ragflow_api_key or not dataset:
                raise UpstreamError("请先配置 RAGFLOW_API_KEY 和 RAGFLOW_DATASET_ID")
            paper.status, paper.error, paper.dataset_id = "parsing", None, dataset
            session.commit()
            if not paper.document_id:
                content = (self.s.data_dir / "papers" / (paper.sha256 + ".pdf")).read_bytes()
                paper.document_id = rag.upload(dataset, paper.filename, content)
                # Persist upstream mapping before parse so retries reuse the uploaded document.
                session.commit()
            document = paper.document_id
        if not request.get("_parse_started"):
            rag.parse(dataset, document)
            request = {**request, "_parse_started": time.time()}
            with self.db.session() as session:
                session.get(Task, task_id).request = request
                session.commit()
        data = rag.document(dataset, document)
        status = str(data.get("run", "")).upper()
        progress = float(data.get("progress") or 0)
        self.progress(task_id, {"node": "parsing", "progress": progress, "run": status})
        if status in ("FAIL", "FAILED", "4", "CANCEL", "5") or progress < 0:
            raise UpstreamError("RAGFlow 解析失败或已取消，请在 RAGFlow 检查解析日志后重试")
        # Go ingestion may report progress=1 before indexing/chunk_count is committed.
        # Explicit active status takes precedence over progress, including legacy codes.
        active = status in ("RUNNING", "SCHEDULED", "PENDING", "QUEUED", "PROCESSING", "1", "2")
        if status in ("DONE", "3") or (progress >= 1 and not active):
            if not data.get("chunk_count"):
                raise UpstreamError("解析未生成可检索片段，请检查扫描件或文档内容")
            with self.db.session() as session:
                paper = session.get(Paper, request["paper_id"])
                paper.status = "ready"
                session.commit()
            return {"paper_id": request["paper_id"]}
        if time.time() - request["_parse_started"] > self.s.parse_timeout:
            raise UpstreamError("论文解析等待超时，可检查 RAGFlow 状态后重试")
        # Yield instead of sleeping inside ingestion: other uploads and questions may run.
        with self.db.session() as session:
            task = session.get(Task, task_id)
            task.request = {**request, "_next_poll": time.time() + 2}
            task.status = "waiting"
            session.commit()
        return None

    def step(self) -> bool:
        with self.db.session() as session:
            candidates = session.scalars(select(Task).where(Task.status.in_(["queued", "waiting"])).order_by(Task.status, Task.created_at)).all()
            task = next((t for t in candidates if t.request.get("_next_poll", 0) <= time.time()), None)
            if not task:
                return False
            claimed = session.execute(update(Task).where(Task.id == task.id, Task.status == task.status).values(status="running"))
            if claimed.rowcount != 1:
                session.rollback()
                return True
            task_id, kind, request = task.id, task.kind, task.request
            session.commit()
        started = time.monotonic()
        rag, llm = None, None
        try:
            rag = self.rag_factory(self.s)
            if kind == "ingest":
                result = self.ingest(task_id, request, rag)
                if result is None:
                    return True
            else:
                llm = self.llm_factory(self.s)
                with self.db.session() as session:
                    papers = [session.get(Paper, p) for p in request["paper_ids"]]
                    if any(p is None or p.status != "ready" for p in papers):
                        raise WorkflowError("选定论文不可用，请等待解析或重新选择")
                    history = []
                    history_audit = None
                    if request.get("conversation_id"):
                        history, history_audit = scoped_history(session,request['conversation_id'],
                            request['paper_ids'],request.get('message_id'))
                    paper_dicts = [paper_data(p) for p in papers]
                runner = ResearchRunner(self.s, rag, llm, lambda event: self.progress(task_id, event))
                if history_audit is not None:
                    runner.event('history_scope',time.perf_counter(),**history_audit)
                result = runner.run(kind, request.get("question", ""), paper_dicts, history)
                with self.db.session() as session:
                    report = Report(task_id=task_id, title=request.get("question") or kind,
                                    markdown=result["export_markdown"], result=result)
                    session.add(report)
                    session.flush()
                    result["report_id"] = report.id
                    if request.get("conversation_id"):
                        session.add(Message(conversation_id=request["conversation_id"], role="assistant",
                                            content=result["markdown"], paper_ids=request["paper_ids"], result=result))
                    session.commit()
            with self.db.session() as session:
                task = session.get(Task, task_id)
                began = task.request.get("_parse_started")
                task.elapsed_seconds = round(time.time() - began if began else time.monotonic() - started, 3)
                task.result, task.status, task.progress = result, "completed", "完成"
                session.commit()
        except Exception as exc:
            message = safe_error(exc)
            log.error('task_failed task_id=%s kind=%s error_type=%s', task_id, kind, type(exc).__name__)
            with self.db.session() as session:
                task = session.get(Task, task_id)
                task.status, task.error = "failed", message
                if kind == "ingest":
                    paper = session.get(Paper, request["paper_id"])
                    paper.status, paper.error = "failed", message
                session.commit()
        finally:
            if rag:
                rag.close()
            if llm:
                llm.close()
            with self.db.session() as session:
                task = session.get(Task, task_id)
                began = task.request.get("_parse_started")
                task.elapsed_seconds = round(time.time() - began if began else time.monotonic() - started, 3)
                if request.get("conversation_id"):
                    conversation = session.get(Conversation, request["conversation_id"])
                    conversation.busy = False
                session.commit()
        return True


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    s = get_settings()
    db = Database(s)
    db.create()
    worker = Worker(s, db)
    worker.recover()
    log.info("worker_started max_tool_calls=%s", s.max_tool_calls)
    try:
        while True:
            if not worker.step():
                time.sleep(1)
    except KeyboardInterrupt:
        log.info("worker_stopped")


if __name__ == "__main__":
    main()
