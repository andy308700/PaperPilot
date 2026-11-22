"""Literal split qualifiers for same-score comparisons, not general entailment."""
import re
from .fact_coverage import quote_text


def missing_comparison_split(text, sources):
    if not re.search(r'相同|同为|均为|一样|\bsame\b',text,re.I):
        return []
    witnesses=[]
    for e in sources:
        source=quote_text(e['excerpt'])
        for match in re.finditer(r'\bsame\s+(\d+(?:\.\d+)?)\s+(?:exact match|em|accuracy|score)',source):
            if not re.search(r'(?<!\d)'+re.escape(match[1])+r'(?![\d.])',text):continue
            window=source[match.start():match.end()+90]
            split = 'development' if re.search(r'\bdev(?:elopment)?\b',window) else 'test' if re.search(r'\btest\b',window) else None
            if split and not re.search(r'开发集|验证集|\bdev(?:elopment)?\b' if split=='development' else r'测试集|\btest\b',text,re.I):
                witnesses.append(dict(evidence_id=e['id'],split=split,excerpt=window))
    return witnesses
