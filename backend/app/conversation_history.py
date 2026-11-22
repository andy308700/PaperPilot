"""Select bounded same-paper history before limiting the model's context window."""
from sqlalchemy import select

from .db import Message

HISTORY_VERSION='paper-scope-history-v1'


def scoped_history(session,conversation_id,paper_ids,current_message_id=None,*,limit=12,max_scan=1000):
    requested=set(paper_ids);selected=[];scanned=0;excluded=0
    query=select(Message).where(Message.conversation_id==conversation_id)
    if current_message_id:query=query.where(Message.id!=current_message_id)
    result=session.scalars(query.order_by(Message.created_at.desc(),Message.id.desc()).limit(max_scan))
    try:
        for message in result:
            scanned+=1
            if set(message.paper_ids)!=requested:
                excluded+=1;continue
            selected.append(message)
            if len(selected)==limit:break
    finally:result.close()
    selected.reverse()
    history=[{'role':m.role,'content':m.content[:4000]} for m in selected]
    audit={'version':HISTORY_VERSION,'conversation_id':conversation_id,'requested_paper_ids':sorted(requested),
           'selected_message_ids':[m.id for m in selected], 'rewrite_message_ids':[m.id for m in selected[-6:]],
           'scanned_messages':scanned,'excluded_other_scope':excluded,
           'scan_limit_reached':scanned==max_scan and len(selected)<limit}
    return history,audit
