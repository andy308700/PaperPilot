"""Bounded hash-checked PDF supplementation for failed reproduction claims."""
import re
from pathlib import Path

from .component_context import CONTEXT_VERSION,read_sections
from .claim_guard import sentence_spans
from .pdf_evidence import words
from .source_quotes import quote_located

FOCUSED_VERSION='failed-claim-context-v1'


def issue_kind(original):
    text=original['text']+' '+original.get('support_quote','')
    if (re.search(r'相同|\bsame\b',original['text'],re.I)
        and re.search(r'\bEM\b|exact.match|分数|结果|准确率',original['text'],re.I)):return 'comparison'
    if re.search(r'GPU|硬件|小时|hours?|FAISS|index',text,re.I):return 'runtime'
    if re.search(r'BERT|\[CLS\]|编码器|encoders?|维度|dimension',text,re.I):return 'architecture'
    if re.search(r'语料|切分|million|corpus|equal lengths',text,re.I):return 'data'
    if re.search(r'指标|准确率|评价|exact match|accuracy',text,re.I):return 'metrics'
    return 'training'


HINTS={'architecture':'encoder BERT CLS vector dimension question passage representation',
       'data':'corpus documents passages split length million Wikipedia',
       'runtime':'GPU memory hours compute embeddings FAISS index hardware server',
       'metrics':'evaluation accuracy top answer exact match results',
       'comparison':'joint training exact match comparison results pipeline isolation',
       'training':'training objective likelihood negative batch hyperparameter'}


def focused_contexts(paper,data_dir,targets,*,budget=6000,limit=4,sources=()):
    if budget<=0 or limit<=0:return [],'budget_exhausted'
    sha=paper.get('sha256','')
    if not re.fullmatch(r'[a-f0-9]{64}',sha):return [],'no_local_file_mapping'
    path=Path(data_dir)/'papers'/(sha+'.pdf')
    if not path.is_file():return [],'local_file_missing'
    st=path.stat()
    if st.st_size>32*1024*1024:return [],'local_file_too_large'
    try:sections=read_sections(str(path),sha,st.st_mtime_ns,st.st_size)
    except Exception:return [],'local_extraction_failed'
    pools=[]
    for target in targets:
        original=target['original'];kind=issue_kind(original)
        if kind=='architecture' and any(e['id'] in original.get('citations',[]) and e.get('source_kind')=='local_pdf'
                and quote_located(original.get('support_quote',''),e['excerpt']) for e in sources):
            continue  # Split using the supplied section; save a slot for a missing topic.
        query=set(words(original.get('support_quote','')+' '+HINTS[kind]));pool=[]
        for section in sections:
            heading=' / '.join(section['section_path'])
            if re.search(r'references|bibliography|related work',heading,re.I):continue
            for segment in section['segments']:
                text=segment['text']
                spans=list(sentence_spans(text))
                spans.extend(text[i:i+1000] for i in range(0,len(text),750))
                for excerpt in spans:
                    if not 80<=len(excerpt)<=1400:continue
                    score=len(set(words(excerpt))&query)/max(1,len(query))
                    if kind=='comparison' and re.search(r'\bresults\b',heading,re.I):score+=.6
                    if score<.12:continue
                    offset=text.find(excerpt)
                    pool.append((score,section,segment['page'],offset,excerpt))
        pools.append((target,kind,sorted(pool,key=lambda x:-x[0])))
    selected=[];seen=set()
    # First cover distinct issue categories, then additional parents. No model
    # call or unbounded retrieval is added by this local file operation.
    categories=set();ordered=[];later=[]
    for row in pools:
        (ordered if row[1] not in categories else later).append(row);categories.add(row[1])
    for target,kind,pool in ordered+later:
        for score,section,page,offset,excerpt in pool:
            key=(page,excerpt)
            if key in seen or len(excerpt)>budget:continue
            if len(selected)>=limit:break
            selected.append(dict(paper_id=paper['id'],title=paper['title'],
                chunk_id=f'pdf:{sha[:16]}:{page}:focused:{section["ordinal"]}:{offset}',
                excerpt=excerpt,page=page,source_kind='local_pdf',source_view='focused_section',source_sha256=sha,
                section_path=section['section_path'],component_scope=section['component_scope'],
                scope_witness=section['scope_witness'],component_context_version=CONTEXT_VERSION,
                focused_context_version=FOCUSED_VERSION,scope_verified=False,source_chars=len(excerpt),
                topic='定向补证：'+kind,target_claim_id=target['parent_id'],retrieval_id=None,retrieval_rank=None))
            seen.add(key);budget-=len(excerpt);break
    return selected,'matched' if selected else 'no_matching_section'
