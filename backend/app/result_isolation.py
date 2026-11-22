"""Isolate an unchanged score prefix; never rewrite cost scope or values."""
import re


RESULT_ISOLATION_VERSION = 'result-cost-prefix-v1'


def isolate_result_costs(answer):
    events=[]
    for si,section in enumerate(answer.sections):
        items=[]
        spare=12-len(section.statements)
        for ti,item in enumerate(section.statements):
            # The original remains intact, so inherited conditions and plural
            # cost assignments are never guessed or attached to another model.
            match=re.search(r'[，,；;](?=(?:[A-Za-z0-9-]+\s*)?(?:训练成本|计算成本|训练FLOPs|training cost))',item.text,re.I)
            if (spare and item.kind=='fact' and match and item.component=='unspecified'
                    and re.search(r'BLEU|\bEM\b|\bF1\b|准确率|成功率|accuracy|success rate',item.text[:match.start()],re.I)
                    and re.search(r'\d',item.text[:match.start()])
                    and not re.search(r'如果|除非|只有|假设|建议|若|\bif\b|\bunless\b',item.text,re.I)):
                prefix=item.model_copy(update={'text':item.text[:match.start()].rstrip('。')+'。'})
                items.append(prefix);spare-=1
                events.append(dict(version=RESULT_ISOLATION_VERSION,id=f'S{si+1}.{ti+1}',
                    action='isolate_result_from_cost',original_statement=item.model_dump(),
                    result_prefix=prefix.text,human_verified=False))
            items.append(item)
        section.statements=items
    return answer,events


def deduplicate_supported_parents(answer,events):
    """If the entire original passes, keep it and remove its redundant prefix."""
    for si,section in enumerate(answer.sections):
        for event in events:
            if not event['id'].startswith(f'S{si+1}.'):continue
            if any(s.kind=='fact' and s.text==event['original_statement']['text']
                   and s.citations[:len(event['original_statement']['citations'])]==event['original_statement']['citations']
                   for s in section.statements):
                section.statements=[s for s in section.statements if not (s.text==event['result_prefix']
                    and s.citations[:len(event['original_statement']['citations'])]==event['original_statement']['citations'])]
    return answer
