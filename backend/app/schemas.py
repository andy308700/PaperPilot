from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from .atomicity import setting_fields


class ResearchRequest(BaseModel):
    kind: Literal["read", "compare", "reproduce", "ideas"]
    paper_ids: list[str] = Field(min_length=1, max_length=5)
    question: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def check_count(self):
        self.paper_ids = list(dict.fromkeys(self.paper_ids))
        if self.kind == "compare" and len(self.paper_ids) < 2:
            raise ValueError("对比需要选择 2～5 篇论文")
        if self.kind != "compare" and len(self.paper_ids) != 1:
            raise ValueError("此任务需要选择一篇论文")
        return self


class ChatRequest(BaseModel):
    paper_ids: list[str] = Field(min_length=1, max_length=5)
    question: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def nonblank(self):
        self.question = self.question.strip()
        if not self.question:
            raise ValueError("问题不能为空")
        self.paper_ids = list(dict.fromkeys(self.paper_ids))
        return self


class Statement(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    kind: Literal["fact", "inference", "hypothesis", "unknown"] = "fact"
    citations: list[str] = Field(default_factory=list, max_length=16)
    component: Literal["retriever", "reader", "generator", "critic", "encoder", "model", "baseline", "joint", "unspecified"] = "unspecified"
    support_quote: str = Field(default="", max_length=2000)


class Section(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    statements: list[Statement] = Field(min_length=1, max_length=12)


class GroundedAnswer(BaseModel):
    sections: list[Section] = Field(min_length=1, max_length=12)


class ReproductionAnswer(GroundedAnswer):
    """复现初稿以12～18条fact/inference为目标，所有sections合计最多24条；unknown不计入。"""
    @model_validator(mode='after')
    def review_budget(self):
        if sum(s.kind in ('fact','inference') for sec in self.sections for s in sec.statements)>24:
            raise ValueError('复现报告最多24条fact/inference；请合并重复项或保留最相关主张，不得超过审核预算')
        return self


class ReproductionDraftItemWire(Statement):
    section:str=Field(min_length=1,max_length=200)
    text:str=Field(min_length=1,max_length=5000,description='每条最多一个训练设置；epoch、batch size、学习率、warmup等分别成条。设备型号/数量/显存可合为一个硬件配置。')


class ReproductionDraftItem(ReproductionDraftItemWire):
    @model_validator(mode='after')
    def atomic_setting(self):
        fields=setting_fields(self.text)
        if self.kind in ('fact','inference') and len(fields)>1:
            raise ValueError('one_setting_per_statement:'+','.join(fields))
        return self


class ReproductionDraft(BaseModel):
    """平铺复现初稿：draft_items最多24项，含unknown；每项一个原子主张。"""
    model_config=ConfigDict(extra='forbid')
    draft_items:list[ReproductionDraftItem]=Field(min_length=1,max_length=24)
    _atomicity_isolations:list[dict]=PrivateAttr(default_factory=list)

    @model_validator(mode='after')
    def section_budget(self):
        if len({s.section for s in self.draft_items})>12:raise ValueError('max_12_sections')
        counts={}
        for item in self.draft_items:counts[item.section]=counts.get(item.section,0)+1
        if any(n>12 for n in counts.values()):raise ValueError('max_12_items_per_section')
        return self

    def to_answer(self):
        groups={}
        for item in self.draft_items:
            groups.setdefault(item.section,[]).append(Statement.model_validate(item.model_dump(exclude={'section'})))
        return ReproductionAnswer(sections=[Section(title=k,statements=v) for k,v in groups.items()])


class ReproductionDraftWire(BaseModel):
    model_config=ConfigDict(extra='forbid')
    draft_items:list[ReproductionDraftItemWire]=Field(min_length=1,max_length=24)


def isolate_compound_settings(reply):
    wire=ReproductionDraftWire.model_validate(reply);data=wire.model_dump();isolated=[]
    for index,item in enumerate(wire.draft_items):
        fields=setting_fields(item.text)
        if item.kind in ('fact','inference') and len(fields)>1:
            isolated.append(dict(index=index,original_statement=item.model_dump(),fields=fields,
                                 replacement_kind='unknown'))
            data['draft_items'][index].update(kind='unknown',text='本次检索证据尚未确认分别拆分后的设置：'+', '.join(fields)+'；原合并候选保留在审计中。')
    if not isolated:raise ValueError('No compound settings to isolate')
    result=ReproductionDraft.model_validate(data);result._atomicity_isolations=isolated
    return result,isolated
