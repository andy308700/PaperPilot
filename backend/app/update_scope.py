"""Narrow literal conflicts about frozen encoders; not a semantic verifier."""
import re

from .fact_coverage import quote_text


ENCODERS = {
    'document_encoder': r'(?:document|passage|context)[ -]+encoder|文档编码器|段落编码器|上下文编码器',
    'query_encoder': r'(?:query|question)[ -]+encoder|查询编码器|问题编码器',
}


def frozen_update_conflicts(text, sources):
    conflicts = []
    for component, names in ENCODERS.items():
        name = rf'(?:{names})'
        # Keep each match within its clause; a frozen reader does not freeze a retriever.
        neg = rf'(?:do(?:es)? not|don.t|not)\s+(?:train|fine.tune|update)\s+(?:the\s+)?{name}'
        fixed = rf'(?:keep|fix|freeze)\s+(?:the\s+)?{name}.{{0,30}}?\b(?:fixed|frozen)\b|(?:fix|freeze)\s+(?:the\s+)?{name}|{name}.{{0,12}}?(?:保持固定|不训练|不更新|不微调|被冻结|被固定)|(?:固定|冻结){name}'
        keep_fixed = rf'(?:保持|维持){name}(?:[A-Za-z0-9_]+)?(?:(?:及|与|和)(?:其)?索引)?(?:固定|不变|冻结)'
        denial = rf'{neg}|{fixed}|{keep_fixed}'
        if re.search(denial, text, re.I):
            continue
        active = (re.search(rf'{name}.{{0,24}}?(?:参与训练|接受微调|进行微调|实际更新|被更新)', text, re.I)
                  or re.search(rf'(?:训练|微调|更新).{{0,8}}?{name}', text, re.I)
                  or (re.search(r'可训练参数(?:包括|包含)|trainable parameters include', text, re.I)
                      and re.search(name, text, re.I)))
        if not active:
            continue
        witnesses = []
        for source in sources:
            for sentence in re.split(r'[;；。\n]', quote_text(source['excerpt'])):
                if re.search(denial, sentence, re.I):
                    witnesses.append({'evidence_id': source['id'], 'excerpt': sentence})
        if witnesses:
            conflicts.append({'component': component, 'witnesses': witnesses})
    return conflicts
