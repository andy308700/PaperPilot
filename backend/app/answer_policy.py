"""Conservative publication checks; quote matching does not certify full semantics."""
import re

from .fact_coverage import quote_text
from .source_quotes import quote_located
from .component_context import CONTEXT_VERSION
from .claim_guard import sentence_spans
from .update_scope import frozen_update_conflicts
from .comparison_scope import missing_comparison_split

POLICY_VERSION = 'component-and-evidence-scope-v15-comparison-splits'
COMPONENTS = {'retriever': '检索器', 'reader': '阅读器', 'generator': '生成器',
              'critic': '评论模型', 'encoder': '编码器', 'model': '整体模型', 'baseline': '基线','joint':'联合训练'}
# Unicode word boundaries do not separate Latin component names from Chinese.
# Keep English identifier boundaries while allowing names adjacent to Chinese.
ANCHORS = {name:rf'(?<![A-Za-z0-9_]){name}(?![A-Za-z0-9_])|{chinese}'
           for name,chinese in {'retriever':'检索器','reader':'阅读器','generator':'生成器',
                                'critic':'评论模型|批评模型','encoder':'编码器'}.items()}
TRAINING = r'训练|损失|似然|学习率|优化器|批大小|负例|超参数|采样|train|loss|likelihood|learning rate|batch size|optimizer|hyper.parameter'
TRAINING_ACTION = r'训练|微调|损失|似然|学习率|优化器|反向传播|批大小|负例|\btrain(?:ing|ed)?\b|fine.?tun|\bloss\b|likelihood|learning.rate|batch.size|optimizer|backprop|negative.samples?'
INFERENCE_SCOPE = r'推理|解码|测试时|\binference\b|\bdecoding\b|\btest[ -]time\b'


def inference_setting(item, sources, role):
    """A reviewed role alone cannot bypass the training-subject guard.

    Both the candidate and its literal cited quote must specify inference time.
    Mixed training/inference statements remain subject to training checks.
    """
    quote = item.support_quote
    located = bool(quote_text(quote)) and any(quote_located(quote, e['excerpt']) for e in sources)
    explicit = bool(re.search(INFERENCE_SCOPE, item.text, re.I) and re.search(INFERENCE_SCOPE, quote, re.I))
    mixed = bool(re.search(TRAINING_ACTION, item.text, re.I) or re.search(TRAINING_ACTION, quote, re.I))
    allowed = role in ('inference', 'method') and located and explicit and not mixed
    return dict(allowed=allowed, phase='inference' if allowed else 'unresolved',
                reviewed_role=role, quote_located=located, explicit_scope=explicit, mixed_training=mixed)


def apply_answer_policy(answer, evidence, *, reproduce=False, reviewed_roles=None,reviewed_sources=None,constraints_only=False):
    events = []
    by_id = {e['id']: e for e in evidence}
    for si, section in enumerate(answer.sections):
        for ti, item in enumerate(section.statements):
            before = item.text
            split_witnesses=missing_comparison_split(item.text,[by_id[c] for c in item.citations if c in by_id]) if item.kind in ('fact','inference') else []
            if split_witnesses:
                original=item.model_dump();item.kind='unknown'
                item.text='本次检索证据中的相同分数比较带有数据划分限定，当前陈述未保留该范围；需核对开发集/测试集及正文、附录的比较条件。'
                events.append(dict(id=f'S{si+1}.{ti+1}',action='comparison_split_missing',original_statement=original,witnesses=split_witnesses))
                continue
            conflicts = frozen_update_conflicts(item.text, [by_id[c] for c in item.citations if c in by_id]) if item.kind in ('fact','inference') else []
            if conflicts:
                original = item.model_dump()
                item.kind = 'unknown'
                item.text = '本次检索证据中存在不训练或固定编码器的限定，无法将该组件列为本文实际更新的参数；需区分总参数量与微调范围。'
                events.append(dict(id=f'S{si+1}.{ti+1}', action='frozen_update_conflict', original_statement=original, conflicts=conflicts))
                continue
            if (reproduce and item.kind in ('fact','inference')
                    and re.search(r'(?:训练|优化)目标[^，,。；;]{0,35}最大化[^，,。；;]{0,60}负对数似然',item.text)
                    and not re.search(r'不是|并非|不应|不能',item.text)):
                original=item.model_dump();item.kind='unknown'
                item.text='本次检索证据不足，训练目标方向存在冲突：负对数似然损失应核对最小化方向，不能直接发布为最大化负对数似然。'
                events.append(dict(id=f'S{si+1}.{ti+1}',action='loss_direction_conflict',original_statement=original))
                continue
            if (item.kind in ('fact','inference')
                    and re.search(r'相同|同为|均为|一致|等同|一样|\bsame\b',item.text,re.I) and re.search(r'\d',item.text)
                    and re.search(r'\bEM\b|exact.match|分数|结果|准确率',item.text,re.I)
                    and not re.search(r'附录|appendix|补充材料',item.text,re.I)):
                appendix=[by_id[c] for c in item.citations if c in by_id
                    and by_id[c].get('source_kind')=='local_pdf' and by_id[c].get('section_path')
                    and re.match(r'^(?:[A-Z]\s|Appendix\b)',by_id[c]['section_path'][0])
                    and quote_located(item.support_quote,by_id[c]['excerpt'])]
                for proof in (reviewed_sources or {}).get((si,ti),[]):
                    if proof.get('status')!='located':continue
                    appendix.extend(dict(id=proof['evidence_id'],page=loc['page'],section_path=loc['section_path'])
                        for loc in proof.get('sections',[]) if loc.get('section_path')
                        and re.match(r'^(?:[A-Z]\s|Appendix\b)',loc['section_path'][0]))
                if appendix:
                    original=item.model_dump();item.kind='unknown'
                    item.text='本次检索证据不足，比较目前仅定位到附录；需补查正文结果及比较条件，并明确附录表述范围。'
                    events.append(dict(id=f'S{si+1}.{ti+1}',action='qualify_appendix_comparison',original_statement=original,
                        contexts=[dict(id=e['id'],page=e['page'],section_path=e['section_path']) for e in appendix]))
                    continue
            if constraints_only:continue
            if item.kind == 'unknown':
                # A partial retrieval context cannot establish absence from an entire paper.
                item.text = re.sub(r'原文(?:中)?(?:未说明|未给出|未提供|没有说明|没有给出)|论文(?:中)?(?:未说明|未给出|未提供)',
                                   '本次检索证据尚未确认', item.text)
                if not item.text.startswith('本次检索证据'):
                    item.text = '本次检索证据不足，无法确认：' + item.text[:4970]
                if before != item.text:
                    events.append({'id': f'S{si+1}.{ti+1}', 'action': 'scope_unknown'})
            elif reproduce and item.kind in ('fact', 'inference') and (re.search(TRAINING, item.text, re.I)
                    or (reviewed_roles or {}).get((si,ti))=='training'):
                role=(reviewed_roles or {}).get((si,ti))
                phase=inference_setting(item,[by_id[c] for c in item.citations if c in by_id],role)
                if phase['allowed']:
                    events.append(dict(id=f'S{si+1}.{ti+1}',action='inference_setting_located',**phase))
                    continue
                evaluation=(role=='evaluation' and re.search(r'准确率|指标|\bEM\b|top|表|Single|Multi|evaluation',item.text,re.I)
                            and not re.search(r'采样|训练目标|损失函数|反向传播|学习率|优化器|batch\s*size|likelihood',item.text,re.I))
                if evaluation or (role=='joint' and item.component=='joint'):
                    events.append({'id':f'S{si+1}.{ti+1}','action':'reviewed_nontraining_role','role':role})
                    continue
                quote = quote_text(item.support_quote)
                located = bool(quote) and any(quote_located(item.support_quote,by_id[c]['excerpt'])
                                             for c in item.citations if c in by_id)
                component = item.component
                anchors = {name for name, pattern in ANCHORS.items() if re.search(pattern, item.support_quote, re.I)}
                text_anchors = {name for name, pattern in ANCHORS.items() if re.search(pattern, item.text, re.I)}
                # Retriever and reader training cannot share an ambiguous subject quote.
                subject_ok = (component in anchors and not ({'retriever', 'reader'} <= anchors)
                              and (not text_anchors or component in text_anchors)
                              and not ({'retriever', 'reader'} <= text_anchors)
                              and bool(re.search(TRAINING, item.support_quote, re.I)))
                contexts=[by_id[c] for c in item.citations if c in by_id and quote
                          and quote_located(item.support_quote,by_id[c]['excerpt'])
                          and by_id[c].get('source_kind')=='local_pdf'
                            and by_id[c].get('component_context_version') in ('column-sections-v1','column-sections-v2-wrapped-headings','column-sections-v3-reader-objective','column-sections-v4-smallcaps-critic',CONTEXT_VERSION)]
                scopes={e['component_scope'] for e in contexts if e.get('component_scope')}
                context_ok=(scopes=={component} and not ({'retriever','reader'}<=anchors)
                            and (not text_anchors or component in text_anchors)
                            and not ({'retriever','reader'}<=text_anchors))
                if scopes and scopes!={component}:subject_ok=False
                shared_witnesses=[]
                for context in contexts:
                    if (not context.get('implementation_context') or context.get('component_scope')
                            or context.get('component_context_version')!=CONTEXT_VERSION):continue
                    for sentence in sentence_spans(context['excerpt']):
                        if (quote_located(item.support_quote,sentence)
                                and re.search(r'\ball models (?:are|were) trained\b|\btrain our models\b',quote_text(sentence),re.I)):
                            shared_witnesses.append(dict(id=context['id'],page=context['page'],sentence=sentence))
                shared_model_ok=(component=='model' and located and not text_anchors and not anchors
                                 and not scopes and bool(shared_witnesses))
                subject_ok=subject_ok or context_ok or shared_model_ok
                if not located or not subject_ok:
                    original = item.model_dump()
                    item.kind = 'unknown'
                    item.text = '本次检索证据不足，无法确认该训练设置的组件归属；需分别核对检索器、阅读器或其他组件的原文。'
                    events.append({'id': f'S{si+1}.{ti+1}', 'action': 'withhold_training_subject',
                                   'component': component, 'quote_located': located, 'original_statement': original,
                                   'phase_check':phase})
                else:
                    item.text = f'【{COMPONENTS[component]}】' + item.text[:4980]
                    events.append({'id': f'S{si+1}.{ti+1}', 'action': 'training_subject_located',
                                   'component': component, 'quote_located': True,
                                   'basis':'shared_model_implementation' if shared_model_ok else 'section_context' if context_ok else 'explicit_quote',
                                   'shared_scope_witnesses':shared_witnesses if shared_model_ok else [],
                                   'contexts':[{'id':e['id'],'page':e['page'],'section_path':e['section_path'],
                                                'component_scope':e['component_scope']} for e in contexts]})
    return answer, events
