"""Hash-checked, column-ordered PDF sections for bounded component evidence.

Section scope is a conservative lexical aid, never a human semantic label.
"""
import hashlib
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

from .fact_coverage import quote_text
from .pdf_evidence import words

CONTEXT_VERSION = 'column-sections-v5-implementation-window'
COMPONENT_PATTERNS = {'retriever': r'\bretriever\b', 'reader': r'\breader\b',
                      'generator': r'\bgenerator\b', 'critic': r'\bcritic\b',
                      'encoder': r'\bencoders?\b'}


def smallcaps_title(cells, body_size):
    """Recognize numbered small-cap headings before the body-font filter.

    Keep PDF stream order: some font changes reuse the previous text origin.
    Only heading metadata is normalized; evidence body text is never rewritten.
    """
    text = cells[0][3]
    previous = cells[0][1]
    for _, size, _, fragment in cells[1:]:
        join = previous > size * 1.12 and text[-1:].isupper() and fragment[:1].isupper()
        text += ('' if join else ' ') + fragment
        previous = size
    letters = ''.join(re.findall(r'[A-Za-z]', text))
    largest = max(c[1] for c in cells)
    small = any(.74 * largest <= c[1] <= .86 * largest for c in cells)
    if (small and largest >= body_size - .7 and len(letters) >= 4
            and letters.isupper() and '\n' not in text):
        return re.match(r'^(\d{1,2}(?:\.\d{1,2})*|[A-Z](?:\.\d{1,2})*)\s+([A-Za-z][^\n]{2,100})$', text)
    return None


def section_scope(headings, text):
    title = ' / '.join(headings)
    if re.search(r'joint|联合', title, re.I):
        named={c for c,p in COMPONENT_PATTERNS.items() if re.search(p,title,re.I)}
        return ('joint',title) if len(named)>=2 else ('','')
    named = {c for c, p in COMPONENT_PATTERNS.items() if re.search(p, title, re.I)}
    if re.search(r'passage retrieval|dense retrieval',title,re.I):named.add('retriever')
    if len(named) == 1:
        return next(iter(named)), title
    if named:
        return '', ''
    if (re.search(r'similarity|triplet loss', title, re.I)
            and re.search(r'retrieval accuracy', text, re.I)
            and not re.search(r'\breader\b|\bgenerator\b', text, re.I)):
        return 'retriever', title
    # An explicit introduction of a neural reader plus its span-selection role
    # can scope a neutral QA-system subsection, not a whole generic QA chapter.
    if len(headings) >= 2:
        match = re.search(r'neural reader that outputs[\s\S]{0,650}?span', quote_text(text), re.I)
        if match:
            return 'reader', match.group(0)
    return '', ''


def ordered_lines(page):
    spans = []
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    def visit(text, cm, tm, font, size):
        x, y = tm[4], tm[5]
        if text.strip() and 45 < y < height - 40:
            spans.append((x, y, size, str((font or {}).get('/BaseFont', '')), text.strip()))
    page.extract_text(visitor_text=visit)
    if not spans:return
    weights=Counter()
    for x,y,size,font,text in spans:weights[round(size,1)]+=len(text)
    body_size=weights.most_common(1)[0][0]
    # Small capitals can be ~80% of the main font. Retain them until we have
    # inspected the entire numbered heading; keep the old filter for body text.
    spans=[span for span in spans if span[2]>=body_size*.72]
    # Two columns require substantial text on both sides, not a right-aligned page number.
    two = sum(len(t) for x,y,s,f,t in spans if x < width*.45) > 400 and sum(
        len(t) for x,y,s,f,t in spans if x > width*.5) > 400
    groups = {}
    for x,y,size,font,text in spans:
        col = int(two and x > width*.5)
        key = (col, round(y/2)*2)
        groups.setdefault(key, []).append((x,size,font,text))
    for (col,y), cells in sorted(groups.items(), key=lambda row:(row[0][0],-row[0][1])):
        smallcaps = smallcaps_title(cells, body_size)
        if smallcaps:
            yield smallcaps.group(0), smallcaps
            continue
        cells = [c for c in cells if c[1] >= body_size - .7]
        if not cells:continue
        # PDF text fragments can reuse the line origin for inline italics/math;
        # preserve stream order for ties rather than sorting by font or text.
        cells.sort(key=lambda cell:cell[0])
        text = ' '.join(c[3] for c in cells)
        bold = any(re.search(r'Bold|Medi|Semibold', c[2], re.I) and c[1] >= 10 for c in cells)
        heading = re.match(r'^(\d{1,2}(?:\.\d{1,2})*|[A-Z](?:\.\d{1,2})*)\s+([A-Za-z][^\n]{2,100})$',text) if bold else None
        yield text, heading


@lru_cache(maxsize=4)
def read_sections(path, sha, mtime_ns, size):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('PDF hash mismatch')
    reader = PdfReader(path)
    if reader.is_encrypted or len(reader.pages) > 80:
        raise ValueError('PDF outside section extraction limits')
    sections = []; current = None; parents = []
    for page_no, page in enumerate(reader.pages,1):
        for text, heading in ordered_lines(page):
            if heading:
                number = heading.group(1); level = number.count('.')
                if number[0].isdigit() and any(int(n)>30 for n in number.split('.')):
                    continue  # Bold decimal table cells are not numbered headings.
                parents = parents[:level] + [text]
                current = {'section_path':list(parents),'segments':[], 'ordinal':len(sections)}
                sections.append(current)
            elif current:
                # A heading can wrap after "and"/"&". Keep its continuation
                # in the title rather than losing Reader from the joint scope.
                if (not current['segments'] and re.search(r'(?:\band|&)\s*$',current['section_path'][-1])
                        and re.fullmatch(r'[A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*){0,4}',text)):
                    current['section_path'][-1]+=' '+text
                    parents=list(current['section_path'])
                    continue
                if not current['segments'] or current['segments'][-1]['page'] != page_no:
                    current['segments'].append({'page':page_no,'lines':[]})
                current['segments'][-1]['lines'].append(text)
    for section in sections:
        text = '\n'.join('\n'.join(seg['lines']) for seg in section['segments'])
        component, witness = section_scope(section['section_path'],text)
        section.update(component_scope=component,scope_witness=witness)
        for segment in section['segments']:
            segment['text'] = '\n'.join(segment.pop('lines'))
    return sections


def implementation_section(section):
    return bool(re.search(r'implementation|details.*train|train.*detail|training and computations|hardware|computational|experimental settings',
                          section['section_path'][-1],re.I))


def component_contexts(paper, data_dir, sources, *, budget=12000, limit=8):
    sha = paper.get('sha256','')
    if not re.fullmatch(r'[a-f0-9]{64}',sha):return [], 'no_local_file_mapping'
    path = Path(data_dir)/'papers'/(sha+'.pdf')
    if not path.is_file():return [], 'local_file_missing'
    stat = path.stat()
    if stat.st_size > 32*1024*1024:return [], 'local_file_too_large'
    try:sections = read_sections(str(path),sha,stat.st_mtime_ns,stat.st_size)
    except Exception:return [], 'local_extraction_failed'
    tokens = Counter(words(' '.join(e['excerpt'] for e in sources)))
    candidates = []
    for section in sections:
        implementation=implementation_section(section)
        if not section['component_scope'] and not implementation:continue
        if not re.search(r'train|similarity|triplet loss', ' '.join(section['section_path']),re.I) and section['component_scope']!='reader' and not implementation:
            continue
        for segment in section['segments']:
            text = segment['text']
            for offset in range(0,len(text),1400):
                excerpt = text[offset:offset+1800]
                if len(excerpt)<80:continue
                overlap = sum(min(tokens[w],2) for w in set(words(excerpt)))
                training = bool(re.search(r'train|loss|negative|batch|likelihood|fine.tun',excerpt,re.I))
                candidates.append((overlap+30*training,section,segment['page'],offset,excerpt))
    # Round-robin by scoped section to avoid a long appendix starving the main method.
    selected=[];seen=Counter()
    ranked=sorted(candidates,key=lambda c:-c[0])
    first=[];new_pages=[];other=[];ordinals=set();pages=set()
    for candidate in ranked:
        ordinal=candidate[1]['ordinal']
        page_key=(ordinal,candidate[2])
        (first if ordinal not in ordinals else new_pages if page_key not in pages else other).append(candidate)
        ordinals.add(ordinal)
        pages.add(page_key)
    # An opening reader window can end halfway through sampling and omit the
    # objective entirely. Reserve one additional objective/parameter window
    # before optional pages of sections already represented.
    required=[]
    for candidate in other:
        if (candidate[1]['component_scope']=='reader'
                and re.search(r'training ob|marginal|log.likelihood|batch size|learning rate',candidate[4],re.I)):
            required.append(candidate)
            break
    new_pages.sort(key=lambda c:c[1]['component_scope']!='joint')
    # Reserve one implementation window without inventing a component scope.
    implementation=sorted([c for c in ranked if implementation_section(c[1]) and not c[1]['component_scope']],
        key=lambda c:(not bool(re.search(r'implementation|details.*train|train.*detail|hardware|computational',
                                        c[1]['section_path'][-1],re.I)),-c[0]))[:1]
    occupied=set()
    for score,section,page,offset,excerpt in implementation+first+required+new_pages+other:
        if len(selected)>=limit:break
        key=(section['ordinal'],page,offset)
        if key in occupied:continue
        if seen[section['ordinal']]>=3 or len(excerpt)>budget:continue
        occupied.add(key)
        seen[section['ordinal']]+=1;budget-=len(excerpt)
        selected.append({'paper_id':paper['id'],'title':paper['title'],
            'chunk_id':f'pdf:{sha[:16]}:{page}:section:{section["ordinal"]}:{offset}',
            'excerpt':excerpt,'page':page,'source_kind':'local_pdf','source_view':'section',
            'source_sha256':sha,'section_path':section['section_path'],
            'component_scope':section['component_scope'],'scope_witness':section['scope_witness'],
            'implementation_context':implementation_section(section),
            'component_context_version':CONTEXT_VERSION,'scope_verified':False,
            'source_chars':len(excerpt),'layout_verified':False,'topic':'组件章节补证',
            'retrieval_id':None,'retrieval_rank':None})
    return selected, 'matched' if selected else 'no_scoped_section'
