"""Two fixed external-token masks on an immutable saved H trace."""
from . import excess_trim,hybrid_closure,trim_collision
from .historical_bridge_certificate import require


def build(record,baseline,guard=lambda:None):
    raw=baseline['raw_tokens'];kept=baseline['retained_raw_positions']
    require(record['geometry']==dict(outer=125,inner=19,overlap=12) and len(raw)==234,'Fixed source/geometry')
    arms=[]
    for name,position,value,local,span in [('zero',25,'0',10,[19,20]),('close',26,')',11,[20,21])]:
        guard();token=raw[position]
        require(token==dict(raw_position=position,local=local,chunk=1,value=value,kind='copy',source=span),'Fixed token identity')
        indices,word=excess_trim.insert(raw,kept,[position]);deleted=[p for p in range(len(raw)) if p not in indices]
        require(len(indices)==127 and len(deleted)==107 and set(baseline['deleted_raw_positions'])-set(deleted)=={position},'One restored identity only')
        require(set(range(15,25)).issubset(deleted),'Ten duplicates remain deleted')
        local_indices=[raw[p]['local'] for p in indices if raw[p]['chunk']==1]
        size=len(record['chunks'][1]['tokens']);suffix=local_indices==list(range(local_indices[0],size))
        direct=''.join(t['value'] for c in record['chunks'] for i,t in enumerate(c['tokens']) if i>=c['drop'] or (c['id']==1 and i==local))
        require(direct==word,'Independent mask construction')
        description=hybrid_closure.describe(word)
        require(description['balance']['final']==(0 if name=='zero' else -1),'Known net balance change')
        arms.append(dict(name=name,restored_tokens=[token],retained_raw_positions=indices,deleted_raw_positions=deleted,
            word=word,description=description,chunk1_retained_local=local_indices,contiguous_suffix=suffix,
            drop_equivalent=local_indices[0] if suffix else None,
            selected_status=[trim_collision.status(raw,indices,x['raw_positions'],x['run']['word']) for x in baseline['occurrences']]))
    return dict(arms=arms)
