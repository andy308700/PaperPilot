"""Exact raw spans and existing typography normalization are independent checks."""
import re
from .fact_coverage import quote_text


def normalized_quote(text):
    # Some extractors turn a line-end hyphen into "pas- sage" rather than
    # "pas-\nsage". Handle that typography only; retain digits and punctuation.
    return quote_text(re.sub(r'(?<=[a-zA-Z])-\s+(?=[a-zA-Z])', '', text))


def quote_located(quote,text):
    # A literal window ending at a hyphen/newline remains valid even if normalizing
    # the whole source joins that word. Never normalize numbers or reorder words.
    return bool(quote.strip()) and (quote in text or normalized_quote(quote) in normalized_quote(text))
