"""Deterministic, paper-agnostic query expansion and auditable retrieval snapshots."""
import math

QUERY_VERSION = "title-intent-v2-training"
INTENTS = {
    "problem": (("研究问题", "要解决", "动机", "research problem", "motivation"),
                "研究问题 动机 abstract introduction research problem motivation"),
    "contribution": (("贡献", "创新", "contribution", "novelty"), "核心贡献 main contributions novelty"),
    "method": (("方法", "架构", "原理", "基线", "method", "architecture", "baseline"),
               "方法 method architecture algorithm training objective baseline"),
    "training": (("正例", "负例", "正样本", "负样本", "训练目标", "损失", "negative", "positive", "supervision", "loss"),
                 "training positive passages negative sampling in-batch negatives hard negatives supervision loss"),
    "experiment": (("实验", "数据集", "指标", "消融", "experiment", "dataset", "metric", "ablation"),
                   "实验 experiments datasets evaluation metrics results ablation"),
    "limitation": (("局限", "证据不足", "未解决", "limitation", "failure"),
                   "局限 limitations discussion failure analysis future work"),
    "reproduce": (("复现", "超参数", "运行环境", "reproduce", "hyperparameter"),
                  "复现 implementation training hyperparameters environment evaluation"),
}


def expand_query(title: str, question: str, topic: str = "回答问题") -> str:
    # Fixed report topics get their own intent; chat/follow-ups use the actual question.
    intent_text = question if topic == "回答问题" else topic
    lower = intent_text.casefold()
    hints = [hint for words, hint in INTENTS.values() if any(word in lower for word in words)]
    # Preserve specific questions unchanged except for title; do not add unrelated topics.
    return "\n".join(x for x in [title.strip()[:240], question.strip(), " ".join(hints)] if x)


def ranked_chunks(chunks: list[dict]) -> list[dict]:
    """Keep order and content as received; absent/non-numeric scores stay null."""
    rows = []
    for i, chunk in enumerate(chunks, 1):
        def score(key):
            value = chunk.get(key)
            return value if type(value) in (float, int) and math.isfinite(value) else None
        rows.append({
            "rank": chunk.get("retrieval_rank", i),
            "chunk_id": chunk.get("id") or chunk.get("chunk_id"),
            "document_id": chunk.get("document_id"),
            "scores": {k: score(k) for k in ("similarity", "vector_similarity", "term_similarity")},
            "content": chunk.get("content") or chunk.get("content_with_weight") or "",
        })
    return rows


def context_decisions(evidence: list[dict], packed: list[dict]) -> list[dict]:
    selected = {e["id"]: (i, e) for i, e in enumerate(packed, 1)}
    rows = []
    for item in evidence:
        entry = selected.get(item["id"])
        order, final = entry if entry else (None, None)
        original_chars = item.get("source_chars", len(item["excerpt"]))
        context_chars = len(final["excerpt"]) if final else 0
        rows.append({"evidence_id": item["id"], "paper_id": item["paper_id"], "chunk_id": item["chunk_id"],
                     "context_order": order, "source_chars": original_chars,
                     "stored_chars": len(item["excerpt"]), "context_chars": context_chars,
                     "decision": "dropped_budget" if final is None else
                         "truncated" if context_chars < original_chars else "included"})
    return rows
