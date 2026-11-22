import re
from typing import Any

import httpx

from .config import Settings


class UpstreamError(Exception):
    pass


class RagflowClient:
    """RAGFlow v1.0.0-rc2 built-in parser adapter. Never retries uploads implicitly."""

    def __init__(self, settings: Settings, transport=None):
        self.settings = settings
        self.http = httpx.Client(
            base_url=settings.ragflow_url.rstrip("/"),
            headers={"Authorization": f"Bearer {settings.ragflow_api_key}"},
            timeout=settings.request_timeout,
            transport=transport,
        )

    def close(self):
        self.http.close()

    def call(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = self.http.request(method, path, **kwargs)
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise UpstreamError(f"RAGFlow 请求失败 ({type(exc).__name__})，请检查服务及认证配置") from exc
        if body.get("code") != 0:
            # Don't expose upstream messages: they may contain credentials or document text.
            raise UpstreamError(f"RAGFlow 业务错误 code={body.get('code')}")
        return body.get("data")

    def dataset_path(self, dataset_id: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset_id):
            raise UpstreamError("知识库 ID 配置无效")
        return f"/api/v1/datasets/{dataset_id}"

    def create_dataset(self, name: str):
        body = {"name": name, "parse_type": 1, "parser_id": "general"}
        if self.settings.ragflow_embedding_model:
            body["embedding_model"] = self.settings.ragflow_embedding_model
        return self.call("POST", "/api/v1/datasets", json=body)

    def upload(self, dataset: str, filename: str, content: bytes) -> str:
        data = self.call("POST", self.dataset_path(dataset) + "/documents", files={"file": (filename, content, "application/pdf")})
        if not isinstance(data, list) or not data or not data[0].get("id"):
            raise UpstreamError("RAGFlow 上传返回格式不符合锁定版本")
        return data[0]["id"]

    def parse(self, dataset: str, document: str):
        self.call("POST", self.dataset_path(dataset) + "/chunks", json={"document_ids": [document]})

    def document(self, dataset: str, document: str) -> dict:
        data = self.call("GET", self.dataset_path(dataset) + "/documents", params={"id": document, "page_size": 1})
        docs = data.get("docs", [])
        match = next((d for d in docs if d.get("id") == document), None)
        if not match:
            raise UpstreamError("RAGFlow 中未找到该论文，检查文档和知识库映射")
        # The pinned Go server emits ingestion_status; legacy responses use run.
        raw_status = str(match.get("run") or match.get("ingestion_status") or "UNSTART").upper()
        status = {"COMPLETED": "DONE", "FAILED": "FAIL", "STOPPED": "CANCEL"}.get(raw_status, raw_status)
        return {**match, "run": status}

    def retrieve(self, question: str, dataset: str, documents: list[str], *, basic=False) -> list[dict]:
        if not documents:
            raise ValueError("必须限定论文范围")
        body = {
            "question": question, "dataset_ids": [dataset], "document_ids": documents,
            "page": 1, "page_size": self.settings.retrieval_keep,
            "knn_top_k": self.settings.retrieval_candidates,
            "knn_num_candidates": max(60, self.settings.retrieval_candidates),
            "rerank_candidates_count": self.settings.retrieval_candidates,
            "keywords_similarity_weight": 0.3, "similarity_threshold": 0.2,
        }
        if not basic and self.settings.ragflow_rerank_id:
            body["rerank_id"] = self.settings.ragflow_rerank_id
        data = self.call("POST", "/api/v1/retrieval", json=body)
        # Defense in depth: reject foreign documents even if upstream filtering regresses.
        return [{**c, "retrieval_rank": rank} for rank, c in enumerate(data.get("chunks", []), 1)
                if c.get("document_id") in documents][:self.settings.retrieval_keep]


def source_page(positions: Any, page_base: int | None, page_count: int) -> int | None:
    """Never infer a page origin. Enable only after a real-PDF compatibility check."""
    if page_base is None or not isinstance(positions, list) or not positions:
        return None
    first = positions[0]
    if not isinstance(first, list) or not first or not isinstance(first[0], int):
        return None
    page = first[0] + (1 if page_base == 0 else 0)
    return page if 1 <= page <= page_count else None
