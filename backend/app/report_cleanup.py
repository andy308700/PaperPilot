"""Conservative display cleanup; keep failed candidates in durable audits."""
import re

from .schemas import GroundedAnswer,Section

CLEANUP_VERSION='unknown-lineage-cleanup-v1'
OWNERS=r'检索器|retriever|阅读器|reader|生成器|generator'
FIELDS={'learning_rate':r'学习率|learning rate','optimizer':r'优化器|optimizer',
        'epochs':r'训练轮数|训练轮次|epochs?','warmup':r'warmup|预热', 'seed':r'随机种子|random seed'}


def missing_settings(statement):
    if statement.kind!='unknown' or statement.citations:return set()
    text=statement.text
    if re.search(r'\d|数据集|开发|测试|联合|joint|baseline|dataset|条件|方案',text,re.I) or re.search(r'\b[A-Z][A-Za-z0-9_-]+\b',text):return set()
    if not re.search(r'未确认|证据不足|未说明',text):return set()
    matches=list(re.finditer(OWNERS,text,re.I));pairs=set()
    for i,match in enumerate(matches):
        owner={'检索器':'retriever','阅读器':'reader','生成器':'generator'}.get(match.group(),match.group().lower())
        segment=text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)]
        pairs.update((owner,field) for field,pattern in FIELDS.items() if re.search(pattern,segment,re.I))
    return pairs


def cleanup_answer(answer,repair_audits=(),claim_audits=()):
    removed=set();events=[]
    for row in claim_audits:
        if not row.get('component_conflict'):continue
        original=row['original_statement']
        for si,section in enumerate(answer.sections):
            for ti,s in enumerate(section.statements):
                if (s.kind=='unknown' and s.component==original['component']
                    and s.support_quote==original['support_quote'] and set(s.citations)==set(original['citations'])):
                    removed.add((si,ti));events.append(dict(action='exclude_component_conflict',original_statement=original,
                        reason=row['reason']))
    # Failed repair children add no verified conclusion while their original
    # failed parent is still displayed. Match the whole appended section first.
    for audit in repair_audits:
        lineage=audit.get('lineage',[])
        if not lineage:continue
        expected=[x['system_output'] for x in lineage]
        index=audit.get('appendix_section_index',len(answer.sections)-1)
        if not (0<=index<len(answer.sections)):continue
        if [s.model_dump() for s in answer.sections[index].statements]!=expected:continue
        for ti,row in enumerate(lineage):
            if row['system_output']['kind']=='unknown' and not row['parent_replaced']:
                removed.add((index,ti));events.append(dict(action='hide_failed_child',parent_id=row['parent_id'],
                    original_statement=row['system_output'],reason='Original parent failure remains visible.'))
    candidates=[(si,ti,s,missing_settings(s)) for si,sec in enumerate(answer.sections) for ti,s in enumerate(sec.statements)
                if (si,ti) not in removed]
    for si,ti,s,pairs in candidates:
        if not pairs:continue
        larger=next(((sj,tj) for sj,tj,other,other_pairs in candidates
            if (sj,tj)!=(si,ti) and (pairs<other_pairs or pairs==other_pairs and (sj,tj)<(si,ti))),None)
        if larger:
            removed.add((si,ti));events.append(dict(action='merge_missing_settings',original_statement=s.model_dump(),
                covered_by=list(larger),missing_fields=sorted(pairs)))
    sections=[]
    for si,section in enumerate(answer.sections):
        statements=[s for ti,s in enumerate(section.statements) if (si,ti) not in removed]
        if statements:sections.append(Section(title=section.title,statements=statements))
    result=GroundedAnswer(sections=sections)
    return result,dict(version=CLEANUP_VERSION,events=events,hidden=len(removed),facts_changed=False)
