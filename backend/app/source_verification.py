"""Locate review proofs in the hash-mapped PDF, independently of retrieved text."""
import re
from pathlib import Path

from .component_context import read_sections
from .pdf_evidence import cached_views
from .source_quotes import quote_located

SOURCE_VERSION = 'hash-pdf-proof-v2-section-locations'


def verify_pdf_quote(quote, source, papers, data_dir):
    paper = papers.get(source.get('paper_id'), {})
    sha = paper.get('sha256', '')
    if not re.fullmatch(r'[a-f0-9]{64}', sha):
        return {'status': 'unavailable', 'reason': 'no_local_file_mapping', 'pages': []}
    path = Path(data_dir) / 'papers' / (sha + '.pdf')
    if not path.is_file():
        return {'status': 'unavailable', 'reason': 'local_file_missing', 'pages': []}
    stamp = path.stat()
    if stamp.st_size > 32 * 1024 * 1024:
        return {'status': 'unavailable', 'reason': 'local_file_too_large', 'pages': []}
    try:
        views = cached_views(str(path), sha, stamp.st_mtime_ns, stamp.st_size)
        sections = read_sections(str(path), sha, stamp.st_mtime_ns, stamp.st_size)
    except Exception:
        return {'status': 'unavailable', 'reason': 'local_extraction_failed', 'pages': []}
    pages = {i for i, pair in enumerate(views, 1) if any(quote_located(quote, text) for text in pair)}
    locations=[]
    for section in sections:
        for seg in section['segments']:
            if quote_located(quote,seg['text']):
                pages.add(seg['page']);locations.append(dict(page=seg['page'],section_path=section['section_path'],
                    component_scope=section.get('component_scope','')))
    return {'status': 'located' if pages else 'not_located', 'pages': sorted(pages),
            'source_sha256': sha, 'version': SOURCE_VERSION,'sections':locations}
