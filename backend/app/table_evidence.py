"""Conservative table candidates from intact PDF content-stream rows, never repaired digits."""
import re
import unicodedata
from itertools import combinations

CELL = r'(?:[-+]?\d+(?:\.\d+)?%?|[-–])'
ROW = re.compile(r'^(?P<label>.*?[A-Za-z].*?)\s+(?P<values>'+CELL+r'(?:\s+'+CELL+r'){1,})\s*$')


def label_key(text):
    return ' '.join(re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKC',text).casefold()))


def header_tokens(line):
    # Multiword leaves such as "Pick 2" stay together; no numerical value is changed.
    return [t for t in re.findall(r'[A-Za-z][A-Za-z0-9_-]*(?:\s+\d+)?|[^\s()\[\]]+',line)
            if t not in ('(',')','[',']')]


def stream_tables(plain):
    lines=plain.splitlines()
    yield from caption_first_tables(lines)
    for caption_index,line in enumerate(lines):
        if not re.match(r'^\s*Table\s+\d+\s*[:.]',line,re.I):continue
        end=caption_index-1
        while end>=0 and not lines[end].strip():end-=1
        if end<0 or not (last:=ROW.fullmatch(lines[end].strip())):continue
        width=len(last['values'].split());start=end;rows=[]
        while start>=0:
            text=lines[start].strip()
            if not text:start-=1;continue
            match=ROW.fullmatch(text)
            if not match:break
            values=match['values'].split()
            if len(values)!=width:break
            rows.insert(0,{'label':match['label'],'values':values,'source_quote':lines[start]})
            start-=1
        if len(rows)<2 or width<2:continue
        header_index=start
        if header_index<0:continue
        leaves=header_tokens(lines[header_index].strip())
        if not width<=len(leaves)<=width+3:continue
        leaves=leaves[-width:]
        if any(re.fullmatch(CELL,leaf) or not re.search('[A-Za-z]',leaf) for leaf in leaves):continue
        columns=[[leaf] for leaf in leaves];header_start=header_index
        # Explicit dataset parents above distinct parenthesized metric leaves.
        # Retain both paths instead of reducing HotpotQA/EM to just EM.
        if (header_index>0 and re.fullmatch(r'\s*(?:\([A-Za-z]+\)\s*)+',lines[header_index])
                and re.match(r'^\s*(?:Prompt\s+)?(?:Method\w*|Model)\b',lines[header_index-1],re.I)):
            parents=header_tokens(lines[header_index-1])[-width:]
            if len(parents)==width and len(set(map(label_key,parents)))==width:
                columns=[[parent,leaf] for parent,leaf in zip(parents,leaves)];header_start-=1
        # Repeated leaf sequences require unique explicit parent groups.
        if len(set(map(label_key,leaves)))<width:
            period=next((n for n in range(1,width) if width%n==0 and leaves==leaves[:n]*(width//n)),None)
            if not period or header_index==0:continue
            count=width//period;parents=header_tokens(lines[header_index-1].strip())[-count:]
            if len(parents)!=count or len(set(map(label_key,parents)))!=count:continue
            columns=[[parents[i//period],leaf] for i,leaf in enumerate(leaves)]
            header_start-=1
        if len({tuple(map(label_key,c)) for c in columns})!=width:continue
        caption=' '.join(lines[caption_index:caption_index+3])
        excerpt='\n'.join(lines[header_start:caption_index+3]).strip()
        if len(excerpt)>2800:continue
        data={'parser':'content-stream-rows-v1','columns':columns,'rows':rows,
              'header_quotes':lines[header_start:header_index+1],'caption':caption,
              'caption_quote':'\n'.join(lines[caption_index:caption_index+3]),
              'unit':'percent' if re.search(r'\(%\)|\bpercentage\b',caption,re.I) else None}
        yield header_start,excerpt,data
    # A damaged trailing row must not erase earlier intact rows. Keep only the
    # complete prefix, never repair the damaged label or move its digits.
    for start,line in enumerate(lines):
        tokens=header_tokens(line.strip())
        if not tokens or tokens[0].casefold() not in ('method','model'):continue
        leaves=tokens[1:]
        if not 2<=len(leaves)<=12 or len(set(map(label_key,leaves)))!=len(leaves):continue
        if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*',leaf) for leaf in leaves):continue
        rows=[];end=start+1
        while end<len(lines):
            match=ROW.fullmatch(lines[end].strip())
            if not match or len(match['values'].split())!=len(leaves):break
            rows.append(dict(label=match['label'],values=match['values'].split(),source_quote=lines[end]));end+=1
        if len(rows)<2 or end>=len(lines) or re.match(r'^\s*Table\s+\d+\s*[:.]',lines[end],re.I):continue
        captions=[i for i in range(end+1,min(end+4,len(lines))) if re.match(r'^\s*Table\s+\d+\s*[:.]',lines[i],re.I)]
        if not captions:continue
        ci=captions[0];excerpt='\n'.join(lines[start:ci+3]).strip()
        if len(excerpt)>2800:continue
        caption=' '.join(lines[ci:ci+3])
        yield start,excerpt,dict(parser='content-stream-rows-v1',columns=[[leaf] for leaf in leaves],rows=rows,
            header_quotes=[line],caption=caption,caption_quote='\n'.join(lines[ci:ci+3]),unit='percent' if re.search(r'\(%\)|\bpercentage\b',caption,re.I) else None,
            partial_rows=True,excluded_raw_lines=lines[end:ci])


def caption_first_tables(lines):
    """Repeated column groups with an explicit caption above the table.

    Complete rows establish column lexical types. In incomplete rows, keep
    only cells whose column is identical in *every* order-preserving alignment.
    Shared/missing cells stay empty; never split glued numbers or infer values.
    """
    atom=r'(?:\d+(?:\.\d+)?(?:\s*·\s*10\d+)?|[-–])'
    row_re=re.compile(r'^(?P<label>.*?[A-Za-z].*?)\s+(?P<values>'+atom+r'(?:\s+'+atom+r')*)\s*$')
    kind=lambda v:'scientific' if '·' in v else ('missing' if v in ('-','–') else 'number')
    for ci,line in enumerate(lines):
        if not re.match(r'^\s*Table\s*\d+\s*[:.]',line,re.I):continue
        # Narrow to a standalone row-label header, explicit parent groups,
        # then repeated leaf labels; no heuristic treatment of prose headers.
        heads=[i for i in range(ci+1,min(ci+7,len(lines)-2)) if lines[i].strip() in ('Model','Method')]
        if len(heads)!=1:continue
        hi=heads[0];leaves=lines[hi+2].split();width=len(leaves)
        if not 4<=width<=12:continue
        period=next((n for n in range(1,width) if width%n==0 and leaves==leaves[:n]*(width//n)),None)
        if not period:continue
        parents=re.findall(r'[A-Z][A-Z0-9_-]+|[A-Z][a-z]+(?: [A-Z][a-z]+)*(?: \([A-Za-z]+\))?',lines[hi+1])
        if len(parents)!=width//period or ' '.join(parents)!=lines[hi+1].strip():continue
        columns=[[parents[i//period],leaf] for i,leaf in enumerate(leaves)]
        if len({tuple(map(label_key,c)) for c in columns})!=width:continue
        raw=[];end=hi+3
        while end<len(lines):
            match=row_re.fullmatch(lines[end].strip())
            if not match:break
            values=re.findall(atom,match['values'])
            if len(values)>width:break
            raw.append(dict(label=match['label'],values=values,source_quote=lines[end]));end+=1
        full=[r for r in raw if len(r['values'])==width and all(kind(v)!='missing' for v in r['values'])]
        if len(full)<2:continue
        types=[{kind(r['values'][i]) for r in full} for i in range(width)]
        if any(len(t)!=1 for t in types):continue
        rows=[]
        for r in raw:
            alignments=[slots for slots in combinations(range(width),len(r['values']))
                        if all(kind(v)=='missing' or kind(v) in types[j] for v,j in zip(r['values'],slots))]
            if not alignments:continue
            values=['']*width
            for i,v in enumerate(r['values']):
                positions={a[i] for a in alignments}
                if len(positions)==1:values[positions.pop()]=v
            if any(values):rows.append({**r,'values':values})
        excerpt='\n'.join(lines[ci:end]).strip()
        if len(rows)<2 or len(excerpt)>2800:continue
        yield ci,excerpt,dict(parser='content-stream-rows-v1',columns=columns,rows=rows,
            header_quotes=lines[hi:hi+3],caption=' '.join(lines[ci:hi]),
            caption_quote='\n'.join(lines[ci:hi]),unit=None,partial_rows=True,
            alignment='unique-type-preserving-v1')


def resolve_cell(binding,source):
    data=source.get('table_data')
    if source.get('source_kind')!='local_pdf' or not data or data.get('parser')!='content-stream-rows-v1':return None
    row_path=getattr(binding,'row_path',[]) or []
    column_path=getattr(binding,'column_path',[]) or []
    row=label_key(' '.join(row_path) if row_path else binding.row)
    rows=[r for r in data['rows'] if label_key(r['label'])==row]
    if len(rows)!=1:return None
    if column_path:
        columns=[i for i,c in enumerate(data['columns']) if list(map(label_key,c))==list(map(label_key,column_path))]
    else:
        key=label_key(binding.column)
        columns=[i for i,c in enumerate(data['columns']) if key==label_key(c[-1]) or
                 sorted(key.split())==sorted(label_key(' '.join(c)).split())]
    if len(columns)!=1:return None  # A repeated NQ leaf alone cannot select Top-20 vs Top-100.
    return rows[0]['values'][columns[0]]


def complete_layout_tables(layout):
    """Keep rectangular, fully populated layout rows under a literal caption.

    Sparse rows and multi-line row inheritance are never filled. Secondary
    header lines stay in the excerpt; column paths use only unique complete
    primary labels, with metric scope retained in the literal caption.
    """
    lines=layout.splitlines()
    compact=lambda s:re.sub(r' {3,}','\t',s.strip())
    scalar=re.compile(r'(?:\d+(?:\.\d+)?(?:K|M|B|%)?|[-–]|O\((?:[A-Za-z0-9·*/^+−.-]|\([^()]+\))+\))')
    for ci,line in enumerate(lines):
        if not re.match(r'^\s*Table\s*\d+\s*[:.]',line,re.I):continue
        for hi in range(ci+1,min(ci+10,len(lines))):
            header=compact(lines[hi]).split('\t')
            if not 3<=len(header)<=16 or any(not any(c.isalpha() for c in h) or scalar.fullmatch(h) for h in header):continue
            columns=header[1:] if header[0].casefold() in ('model','method','type','layer type') else header
            if len(set(map(label_key,columns)))!=len(columns):continue
            rows=[];end=hi+1;blank=0
            while end<min(hi+40,len(lines)):
                text=compact(lines[end]);cells=text.split('\t')
                if not text:
                    blank+=1
                    if rows and blank>=2:break
                else:
                    blank=0
                    if re.match(r'^Table\s*\d+\s*[:.]',text,re.I):break
                    if (len(cells)==len(columns)+1 and any(c.isalpha() for c in cells[0])
                            and all(scalar.fullmatch(c) for c in cells[1:])):
                        rows.append(dict(label=cells[0],values=cells[1:],source_quote=text))
                end+=1
            excerpt='\n'.join(compact(s) for s in lines[ci:end]).strip()
            if not rows or len(excerpt)>2800:continue
            # An explicit complete header and full row suffice; partial rows
            # do not contribute cells, even if a nearby row implies defaults.
            caption='\n'.join(compact(s) for s in lines[ci:hi] if s.strip())
            yield ci,excerpt,dict(parser='content-stream-rows-v1',columns=[[c] for c in columns],rows=rows,
                header_quotes=[compact(lines[hi])],caption=caption,caption_quote=caption,
                unit=None,partial_rows=True,alignment='complete-layout-rows-v1')
            break


def condition_family(text):
    value=label_key(text)
    if re.search(r'\b(avg|average|mean)\b',value):return 'avg'
    if re.search(r'\bbest\b',value):return 'best'
    return None


def comparison_condition_error(claim,sources,bindings=()):
    """Require explicit settings when candidate values match conditioned rows.

    This is a conservative missing-setting guard, not a general semantic parser.
    """
    text=claim['text'];lower=text.casefold()
    named={'best':bool(re.search(r'(?<![A-Za-z])best(?![A-Za-z])|最佳|最好|最优',lower)),
           'avg':bool(re.search(r'(?<![A-Za-z])(?:avg|average|mean)(?![A-Za-z])|平均|均值',lower))}
    values=set(re.findall(r'\d+(?:\.\d+)?',text))
    cited_papers={e['paper_id'] for e in sources if e['id'] in claim['citations']}
    for source in sources:
        data=source.get('table_data')
        if source.get('source_kind')!='local_pdf' or source['paper_id'] not in cited_papers or not data:continue
        families={condition_family(r['label']) for r in data['rows']}-{None}
        if not {'avg','best'}<=families:continue
        if named['avg'] and named['best']:
            for clause in re.split(r'[，,。；;]',text):
                if (re.search(r'任务|\btasks?\b',clause,re.I) and re.search(r'优势|advantage|outperform',clause,re.I)
                        and not re.search(r'最佳|最好|最优|平均|均值|(?<![A-Za-z])(?:best|avg|average|mean)(?![A-Za-z])',clause,re.I)):
                    return 'comparison_condition_ambiguous'
        for binding in bindings:
            if binding.evidence_id!=source['id']:continue
            key=label_key(' '.join(binding.row_path) if binding.row_path else binding.row)
            matched=[r for r in data['rows'] if label_key(r['label'])==key]
            if len(matched)==1:
                family=condition_family(matched[0]['label'])
                if family and not named[family] and any(named.values()):return 'comparison_condition_conflict'
        for row in data['rows']:
            family=condition_family(row['label'])
            if not family:continue
            base=re.split(r'\(',row['label'],maxsplit=1)[0].strip()
            if not re.search(r'(?<![A-Za-z-])'+re.escape(base)+r'(?![A-Za-z-])',text,re.I):continue
            if not values & {v.rstrip('%') for v in row['values']}:continue
            if not any(named.values()):return 'comparison_condition_missing'
            # Both settings can be discussed in a sentence; their finer assignment remains model-reviewed.
    return None


def metric_pair_error(claim,sources,bindings):
    """For Type/Metric tables with named entity columns, direct pairs share a metric row.

    Deliberately narrow: narrative values and tables with methods on rows are not
    interpreted by this rule. Reject ambiguity rather than selecting another row.
    """
    by_id={e['id']:e for e in sources}
    pairs=re.findall(r'(\d+(?:\.\d+)?%?)\s*(?:对|vs\.?|versus)\s*(\d+(?:\.\d+)?%?)',claim['text'],re.I)
    for left,right in pairs:
        first=[b for b in bindings if b.value.replace(' ','')==left]
        second=[b for b in bindings if b.value.replace(' ','')==right]
        if len(first)!=1 or len(second)!=1:continue
        a,b=first[0],second[0]
        if a.evidence_id!=b.evidence_id:continue
        source=by_id.get(a.evidence_id,{})
        if source.get('source_kind')!='local_pdf':continue
        headers=source.get('table_data',{}).get('header_quotes') or source.get('excerpt','').splitlines()[:1]
        header=' '.join(headers)
        if not re.match(r'\s*(Type|Metric|Measure)\b',header,re.I):continue
        if source.get('table_data'):
            columns=[c[-1] for c in source['table_data']['columns']]
        else:
            columns=[c.strip() for c in header.split('\t') if c.strip()][-2:]
        named=[c for c in columns if re.search(r'(?<![A-Za-z-])'+re.escape(c)+r'(?![A-Za-z-])',claim['text'],re.I)]
        if len(named)<2:continue
        row_a=label_key(' '.join(a.row_path) if a.row_path else a.row)
        row_b=label_key(' '.join(b.row_path) if b.row_path else b.row)
        col_a=label_key(' '.join(a.column_path) if a.column_path else a.column)
        col_b=label_key(' '.join(b.column_path) if b.column_path else b.column)
        if row_a and row_b and (row_a!=row_b or col_a==col_b):return 'comparison_axis_mismatch'
    return None


def binding_subject_error(claim, sources, bindings):
    """Catch explicit 'Method X = value' bound to another named method's row.

    Only complete parsed rows and direct assignments are checked. Narrative,
    grouped cells and implicit subjects remain the semantic reviewer's task.
    """
    by_id = {e['id']: e for e in sources}
    for binding in bindings:
        source = by_id.get(binding.evidence_id, {})
        data = source.get('table_data')
        if source.get('source_kind') != 'local_pdf' or not data:
            continue
        selected = label_key(' '.join(binding.row_path) if binding.row_path else binding.row)
        labels = [r['label'] for r in data['rows']]
        for label in labels:
            if label_key(label) == selected:
                continue
            # A longer row label can contain another method name, so require
            # the assignment immediately after the full label, not a substring.
            pattern = (r'(?<![A-Za-z0-9_+/>\-\u2190-\u21ff])' + re.escape(label)
                       + r'(?:的)?\s*(?:为|是|=|:|：|scores?|achieves?)\s*'
                       + re.escape(binding.value) + r'(?![\d.])')
            if re.search(pattern, claim['text'], re.I):
                return 'binding_subject_mismatch'
    return None
