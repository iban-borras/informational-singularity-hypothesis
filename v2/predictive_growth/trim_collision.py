"""Identity-preserving deletion and restoration certificate for one fixed H case."""
from . import hybrid_closure as hybrid, fragment_adjacency as fragments
from .historical_bridge_certificate import require


def status(raw, retained, selected_positions, word):
    positions={p:i for i,p in enumerate(retained)}
    mapped=[positions[p] for p in selected_positions]
    text=''.join(raw[p]['value'] for p in retained)
    a,z=mapped[0],mapped[-1]+1
    left=text[a-1] if a else '#';right=text[z] if z<len(text) else '#'
    contiguous=mapped==list(range(a,z));maximal=left not in '01' and right not in '01'
    primitive=(left,right)==('(',')')
    return dict(mapped_positions=mapped,span=[a,z],hull=text[a:z],left=left,right=right,contiguous=contiguous,maximal=maximal,primitive=primitive,persists=contiguous and text[a:z]==word and maximal and not primitive)


def build(record,guard=lambda:None):
    raw=[];kept=[]
    for chunk in record['chunks']:
        for local,token in enumerate(chunk['tokens']):
            pos=len(raw);raw.append(dict(raw_position=pos,local=local,**token))
            if local>=chunk['drop']:kept.append(pos)
    require(len(raw)<=304 and len(record['chunks'])<=16,'Fixed geometry bounds')
    actual=''.join(raw[p]['value'] for p in kept);rawtext=''.join(t['value'] for t in raw)
    require(actual==record['actual'] and rawtext==record['no_trim'],'Embedding reconciles both outputs')
    analysis=fragments.analyze(record);selected=fragments.select(record,analysis)
    require(selected is not None and selected['balanced'],'Exposed balanced positive')
    raw_description=hybrid.describe(rawtext);require(not raw_description['collisions'],'Exposed no-trim negative')
    gaps={};occurrences=[]
    for run in selected['runs']:
        a,z=run['span'];mapped=kept[a:z];edges=[];adjacencies=[]
        for left,right in zip(range(a-1,z),range(a,z+1)):
            lo=-1 if left<0 else kept[left]
            hi=len(raw) if right==len(kept) else kept[right]
            adjacencies.append(dict(actual_pair=[left,right],raw_pair=[lo,hi],gap_span=[lo+1,hi]))
            if hi>lo+1:
                key=(lo+1,hi);tokens=raw[key[0]:key[1]];text=''.join(t['value'] for t in tokens)
                gaps[key]=dict(raw_span=list(key),actual_boundary=right,text=text,kind='contains-parentheses' if any(c in '()' for c in text) else 'bits-only',tokens=tokens)
                edges.append(list(key))
        touched=[r for r in raw_description['runs'] if any(r['span'][0]<=p<r['span'][1] for p in mapped)]
        occurrences.append(dict(run=run,raw_positions=mapped,adjacencies=adjacencies,deleted_gap_spans=edges,raw_runs_touched=touched,no_trim_status=status(raw,list(range(len(raw))),mapped,run['word'])))
    gaplist=[gaps[key] for key in sorted(gaps)];removed=sorted(set(range(len(raw)))-set(kept))
    variants=[]
    for name,chosen in [(f'gap_{i}',[i]) for i in range(len(gaplist))]+[('all_selected_gaps',list(range(len(gaplist))))]:
        guard();restored=sorted({p for i in chosen for p in range(*gaplist[i]['raw_span'])})
        indices=sorted(set(kept)|set(restored));text=''.join(raw[p]['value'] for p in indices);desc=hybrid.describe(text)
        variants.append(dict(name=name,gaps=chosen,restored_positions=restored,word=text,collisions=desc['collisions'],balance=desc['balance'],selected_status=[status(raw,indices,x['raw_positions'],x['run']['word']) for x in occurrences]))
    return dict(raw_tokens=raw,retained_raw_positions=kept,deleted_raw_positions=removed,actual_analysis=analysis,selected=selected,no_trim_description=raw_description,occurrences=occurrences,gaps=gaplist,restorations=variants)
