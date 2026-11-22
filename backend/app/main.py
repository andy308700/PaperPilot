import asyncio
import hashlib
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pypdf import PdfReader
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError

from .config import Settings, get_settings
from .db import Conversation, Database, Message, Paper, Report, Task
from .schemas import ChatRequest, ResearchRequest


def paper_view(p: Paper) -> dict:
    return {k: getattr(p, k) for k in ("id", "title", "filename", "year", "tags", "status", "error", "page_count", "created_at")}


def task_view(t: Task) -> dict:
    return {k: getattr(t, k) for k in ("id", "kind", "status", "request", "progress", "result", "trace", "error", "elapsed_seconds", "created_at")}


def create_app(settings: Settings | None = None):
    s = settings or get_settings()
    db = Database(s)

    @asynccontextmanager
    async def lifespan(app):
        db.create()
        (s.data_dir / "papers").mkdir(parents=True, exist_ok=True)
        yield
        db.engine.dispose()

    app = FastAPI(title="PaperPilot", version="0.1.0", lifespan=lifespan)
    app.state.db, app.state.settings = db, s
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins.split(","), allow_methods=["GET", "POST", "PATCH"], allow_headers=["Content-Type"])

    def get_or_404(session, cls, identifier):
        item = session.get(cls, identifier)
        if not item:
            raise HTTPException(404, "记录不存在")
        return item

    def require_ready(session, ids):
        for identifier in ids:
            paper = get_or_404(session, Paper, identifier)
            if paper.status != "ready":
                raise HTTPException(409, "请等待选定论文解析完成")

    @app.get("/api/health")
    def health():
        with db.session() as session:
            session.execute(text("SELECT 1"))
        return {"status": "ok", "ragflow_version": s.ragflow_version,
                "ragflow_configured": bool(s.ragflow_api_key and s.ragflow_dataset_id),
                "llm_configured": bool(s.llm_base_url and s.llm_api_key and s.llm_model)}

    @app.get("/api/papers")
    def papers():
        with db.session() as session:
            return [paper_view(p) for p in session.scalars(select(Paper).order_by(Paper.created_at.desc()))]

    @app.post("/api/papers", status_code=202)
    async def upload(file: UploadFile = File(...), tags: str = Form(""), year: int | None = Form(None)):
        filename = (file.filename or "paper.pdf").replace("\\", "/").split("/")[-1]
        if not filename.lower().endswith(".pdf") or len(filename) > 255:
            raise HTTPException(422, "请上传文件名不超过 255 字符的 PDF")
        if year is not None and not 1900 <= year <= 2100:
            raise HTTPException(422, "年份须在 1900～2100 之间")
        content = bytearray()
        while chunk := await file.read(1024 * 1024):
            content.extend(chunk)
            if len(content) > s.max_upload_mb * 1024 * 1024:
                raise HTTPException(413, f"文件不能超过 {s.max_upload_mb} MB")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(422, "文件不是有效 PDF")
        try:
            reader = await asyncio.to_thread(PdfReader, io.BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("encrypted")
            page_count = len(reader.pages)
            if not 0 < page_count <= 500:
                raise ValueError("page count")
        except Exception:
            raise HTTPException(422, "PDF 无法读取、被加密或超过 500 页") from None
        digest = hashlib.sha256(content).hexdigest()
        with db.session() as session:
            existing = session.scalar(select(Paper).where(Paper.sha256 == digest))
            if existing:
                task = session.scalar(select(Task).where(Task.kind == "ingest").order_by(Task.created_at.desc()).filter(
                    Task.request["paper_id"].as_string() == existing.id))
                return {"paper": paper_view(existing), "task_id": task.id if task else None, "duplicate": True}
            directory = s.data_dir / "papers"
            directory.mkdir(parents=True, exist_ok=True)
            # Content-addressed filename: no user-controlled path reaches the filesystem.
            (directory / (digest + ".pdf")).write_bytes(content)
            paper = Paper(sha256=digest, title=Path(filename).stem[:500], filename=filename, page_count=page_count,
                          tags=[t.strip()[:60] for t in tags.split(",") if t.strip()][:10], year=year)
            session.add(paper)
            try:
                session.flush()
                task = Task(kind="ingest", request={"paper_id": paper.id})
                session.add(task)
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = session.scalar(select(Paper).where(Paper.sha256 == digest))
                return {"paper": paper_view(existing), "duplicate": True, "task_id": None}
            return {"paper": paper_view(paper), "task_id": task.id, "duplicate": False}

    @app.get("/api/papers/{paper_id}")
    def paper(paper_id: str):
        with db.session() as session:
            return paper_view(get_or_404(session, Paper, paper_id))

    @app.get("/api/papers/{paper_id}/pdf")
    def pdf(paper_id: str):
        with db.session() as session:
            paper = get_or_404(session, Paper, paper_id)
            return FileResponse(s.data_dir / "papers" / (paper.sha256 + ".pdf"), media_type="application/pdf")

    @app.post("/api/papers/{paper_id}/retry", status_code=202)
    def retry(paper_id: str):
        with db.session() as session:
            get_or_404(session, Paper, paper_id)
            claimed = session.execute(update(Paper).where(Paper.id == paper_id, Paper.status == "failed").values(status="uploaded", error=None))
            if claimed.rowcount != 1:
                raise HTTPException(409, "只有失败的论文可以重试")
            task = Task(kind="ingest", request={"paper_id": paper_id})
            session.add(task)
            session.commit()
            return {"task_id": task.id}

    @app.post("/api/conversations", status_code=201)
    def create_conversation():
        with db.session() as session:
            conversation = Conversation()
            session.add(conversation)
            session.commit()
            return {"id": conversation.id}

    @app.get("/api/conversations/{conversation_id}/messages")
    def history(conversation_id: str):
        with db.session() as session:
            get_or_404(session, Conversation, conversation_id)
            return [{"id": m.id, "role": m.role, "content": m.content, "paper_ids": m.paper_ids, "result": m.result}
                    for m in session.scalars(select(Message).where(Message.conversation_id == conversation_id).order_by(Message.created_at))]

    async def stream_task(task_id: str, request: Request):
        yield "event: accepted\ndata: " + json.dumps({"task_id": task_id}) + "\n\n"
        previous = None
        while not await request.is_disconnected():
            with db.session() as session:
                task = session.get(Task, task_id)
                snapshot = {"status": task.status, "progress": task.progress, "steps": len(task.trace)}
                done, failed, result, error = task.status == "completed", task.status == "failed", task.result, task.error
            if done:
                yield "event: result\ndata: " + json.dumps(result, ensure_ascii=False) + "\n\n"
                return
            if failed:
                yield "event: error\ndata: " + json.dumps({"detail": error}, ensure_ascii=False) + "\n\n"
                return
            if snapshot != previous:
                yield "event: progress\ndata: " + json.dumps(snapshot, ensure_ascii=False) + "\n\n"
                previous = snapshot
            else:
                yield ": heartbeat\n\n"
            await asyncio.sleep(1)

    @app.post("/api/conversations/{conversation_id}/messages")
    def chat(conversation_id: str, body: ChatRequest, request: Request):
        with db.session() as session:
            get_or_404(session, Conversation, conversation_id)
            require_ready(session, body.paper_ids)
            claimed = session.execute(update(Conversation).where(Conversation.id == conversation_id, Conversation.busy.is_(False)).values(busy=True))
            if claimed.rowcount != 1:
                raise HTTPException(409, "该会话仍有任务执行中")
            message = Message(conversation_id=conversation_id, role="user", content=body.question, paper_ids=body.paper_ids)
            session.add(message)
            session.flush()
            task = Task(kind="chat", request={**body.model_dump(), "conversation_id": conversation_id, "message_id": message.id})
            session.add(task)
            session.commit()
            task_id = task.id
        # Emit only validated results; progress is streamed while the durable worker executes.
        return StreamingResponse(stream_task(task_id, request), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/research-tasks", status_code=202)
    def create_task(body: ResearchRequest):
        with db.session() as session:
            require_ready(session, body.paper_ids)
            task = Task(kind=body.kind, request=body.model_dump())
            session.add(task)
            session.commit()
            return task_view(task)

    @app.get("/api/research-tasks")
    def tasks():
        with db.session() as session:
            return [task_view(t) for t in session.scalars(select(Task).order_by(Task.created_at.desc()).limit(50))]

    @app.get("/api/research-tasks/{task_id}")
    def get_task(task_id: str):
        with db.session() as session:
            return task_view(get_or_404(session, Task, task_id))

    @app.post("/api/research-tasks/{task_id}/retry", status_code=202)
    def retry_task(task_id: str):
        with db.session() as session:
            old = get_or_404(session, Task, task_id)
            if old.status != "failed" or old.kind in ("ingest", "chat"):
                raise HTTPException(409, "请在论文列表重试解析，或在会话中重新提问")
            require_ready(session, old.request["paper_ids"])
            new = Task(kind=old.kind, request=old.request)
            session.add(new)
            session.commit()
            return task_view(new)

    @app.get("/api/reports")
    def reports():
        with db.session() as session:
            return [{"id": r.id, "task_id": r.task_id, "title": r.title, "created_at": r.created_at}
                    for r in session.scalars(select(Report).order_by(Report.created_at.desc()).limit(50))]

    @app.get("/api/reports/{report_id}/export")
    def export(report_id: str):
        with db.session() as session:
            report = get_or_404(session, Report, report_id)
            return Response(report.markdown, media_type="text/markdown; charset=utf-8",
                            headers={"Content-Disposition": f'attachment; filename="paperpilot-{report.id}.md"'})

    return app


app = create_app()
