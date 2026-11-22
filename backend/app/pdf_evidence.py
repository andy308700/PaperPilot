"""Bounded local PDF views supplement retrieval; never rewrite upstream chunks."""
import hashlib
import html
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader
from .table_evidence import stream_tables, complete_layout_tables

PDF_VIEW_VERSION = "local-pdf-views-v8_1-complete-layout"


def words(text):
    return re.findall(r"[a-z]{2,}|\d+(?:\.\d+)?", unicodedata.normalize('NFKC', text).casefold())


def shingles(text):
    tokens = words(html.unescape(re.sub(r'<[^>]+>', ' ', text)))
    return {tuple(tokens[i:i+4]) for i in range(len(tokens)-3)}


def read_views(path: str, sha256: str):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError('PDF hash mismatch')
    reader = PdfReader(path)
    if reader.is_encrypted or len(reader.pages) > 80:
        raise ValueError('PDF outside local extraction limits')
    # Content-stream order and positional layout are independent views, not corrections.
    return tuple((page.extract_text() or '', page.extract_text(extraction_mode='layout') or '')
                 for page in reader.pages)


def table_windows(layout):
    lines = layout.splitlines()
    hits = [i for i, line in enumerate(lines) if re.search(r'\S\s{3,}\S', line)
            and len(re.findall(r'\d+(?:\.\d+)?%?', line)) >= 2]
    groups = []
    for i in hits:
        if groups and i - groups[-1][-1] <= 3:
            groups[-1].append(i)
        else:
            groups.append([i])
    for group in groups:
        if len(group) < 2:
            continue
        start, end = max(0, group[0]-2), min(len(lines), group[-1]+5)
        # Compact repeated layout spaces deterministically; preserve rows and values.
        text = '\n'.join(re.sub(r' {3,}', '\t', l.strip()) for l in lines[start:end]).strip()
        if 40 <= len(text) <= 2800 and re.search(r'\bTable\s+\d+', text, re.I):
            yield start, text


def local_candidates(paper: dict, data_dir: Path, chunks: list[dict]):
    sha = paper.get('sha256', '')
    if not re.fullmatch(r'[a-f0-9]{64}', sha):
        return [], 'no_local_file_mapping'
    path = (data_dir / 'papers' / (sha + '.pdf')).resolve()
    if not path.is_file():
        return [], 'local_file_missing'
    # Cache key includes stat information so a replaced file cannot use stale hash validation.
    stamp = path.stat()
    if stamp.st_size > 32 * 1024 * 1024:
        return [], 'local_file_too_large'
    try:
        views = cached_views(str(path), sha, stamp.st_mtime_ns, stamp.st_size)
    except Exception:
        return [], 'local_extraction_failed'
    anchor = shingles('\n'.join((c.get('content') or c.get('content_with_weight') or '')[:5000] for c in chunks))
    if not anchor:
        return [], 'no_matching_text'
    scored=[(len(shingles(plain)&anchor),i,plain,layout) for i,(plain,layout) in enumerate(views)]
    numeric_page=None
    # A mangled HTML table can lose every four-word shingle while retaining
    # many distinctive decimal cells. Only a unique near-complete fingerprint
    # in the hash-verified PDF may recover that page; repeated tables abstain.
    if any('<table' in c.get('content','').casefold() for c in chunks):
        fingerprints=set(re.findall(r'(?<![\d.])\d+\.\d+(?![\d.])',' '.join(c.get('content','') for c in chunks)))
        if len(fingerprints)>=4:
            matched=[i for _,i,plain,_ in scored if len(fingerprints & set(re.findall(r'(?<![\d.])\d+\.\d+(?![\d.])',plain)))>=max(4,(4*len(fingerprints)+4)//5)]
            if len(matched)==1:numeric_page=matched[0]
    pages=sorted(scored,key=lambda r:(r[1]==numeric_page,r[0]),reverse=True)[:2]
    candidates = []
    wanted={str(n).replace(' ','') for c in chunks for n in c.get('target_numbers',[])}
    original_numbers=set(re.findall(r'\d+(?:\.\d+)?',' '.join(c.get('content','') for c in chunks)))
    missing=wanted-original_numbers
    for score, index, plain, layout in pages:
        if score < 4 and index!=numeric_page:
            continue
        for offset in range(0, len(plain), 1200):
            excerpt = plain[offset:offset+2400]
            present=set(re.findall(r'\d+(?:\.\d+)?',excerpt))
            match = len(shingles(excerpt) & anchor)+50*len(present&wanted)+200*len(present&missing)
            if match >= 4:
                candidates.append((match, 'text', index+1, offset, excerpt, None))
        for offset, excerpt in table_windows(layout):
            match = len(shingles(excerpt) & anchor)
            # A matched paragraph may discuss a nearby table without repeating its cells.
            candidates.append((match + score/10000, 'layout', index+1, offset, excerpt, None))
        for offset,excerpt,table in [*stream_tables(plain),*complete_layout_tables(layout)]:
            match=len(shingles(excerpt)&anchor)+len(set(words(excerpt))&set(words(' '.join(c.get('content','') for c in chunks))))/100
            match+=10*len(set(re.findall(r'\d+(?:\.\d+)?',excerpt))&wanted)
            candidates.append((match+score/10000,'table',index+1,offset,excerpt,table))
    # At most one text and one table view per retrieval; all remain within context budget.
    selected = []
    for view in ('table','layout', 'text'):
        own = [c for c in candidates if c[1] == view]
        if not own:
            continue
        score, _, page, offset, excerpt, table = max(own,key=lambda c:c[0])
        selected.append({'chunk_id': f'pdf:{sha[:16]}:{page}:{view}:{offset}', 'excerpt': excerpt,
                         'page': page, 'source_kind': 'local_pdf', 'source_view': view,
                         'source_sha256': sha, 'source_chars': len(excerpt),
                         'anchor_matches': score, 'layout_verified': False,
                         'match_basis':'unique_decimal_fingerprint' if numeric_page is not None and page==numeric_page+1 else 'text_shingles'})
        if table:selected[-1]['table_data']=table
    return selected, 'matched' if selected else 'no_matching_text'


@lru_cache(maxsize=4)
def cached_views(path, sha, mtime_ns, size):
    return read_views(path, sha)


def augment_audit_evidence(evidence,claims,papers,data_dir,max_chars,existing=(),*,candidate_reader=None):
    """Shared by live workflow and replay: late, scoped and bounded local views."""
    cited={ref for c in claims for ref in c['citations']}
    audit=[e for e in evidence if e['id'] in cited]
    ordered=list(dict.fromkeys(ref for c in claims for ref in c['citations']))
    candidates=sorted(audit,key=lambda e:('<table' not in e['excerpt'].lower(),ordered.index(e['id'])))[:8]
    diagnostics=[];pool={};extras=[];budget=min(6000,max_chars//4)
    candidate_reader=candidate_reader or local_candidates
    for source in candidates:
        paper=papers[source['paper_id']]
        targets=[n for c in claims if source['id'] in c['citations']
                 for n in re.findall(r'(?<![A-Za-z\d])\d+(?:\.\d+)?',c['text'])]
        local,status=candidate_reader(paper,data_dir,[{'content':source['excerpt'],'target_numbers':targets}])
        diagnostics.append({'source_evidence_id':source['id'],'status':status,'paper_id':paper['id']})
        for item in local:pool[(paper['id'],item['chunk_id'])]={**item,'paper_id':paper['id'],'title':paper['title']}
    views={'table':0,'layout':0,'text':0}
    occupied={e['id'] for e in [*evidence,*existing]}
    next_id=1001
    for item in sorted(pool.values(),key=lambda e:(e['source_view']!='table',e['source_view']!='layout',-e.get('anchor_matches',0))):
        view=item['source_view']
        if views[view]>={'table':4,'layout':1,'text':2}[view] or sum(views.values())>=6 or len(item['excerpt'])>budget:continue
        previous=next((e for e in existing if e['paper_id']==item['paper_id'] and e['chunk_id']==item['chunk_id']),None)
        while f'E{next_id}' in occupied:next_id+=1
        extra=previous or {**item,'id':f'E{next_id}','topic':'数值原文复核','retrieval_id':None,'retrieval_rank':None}
        if extra['id'] not in {e['id'] for e in audit}:
            if not previous:extras.append(extra);occupied.add(extra['id'])
            audit.insert(0,extra);budget-=len(extra['excerpt']);views[view]+=1
    return audit,extras,diagnostics
