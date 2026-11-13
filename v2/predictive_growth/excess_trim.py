"""One fixed local ablation: retain duplicate removal, restore only external 0)."""
from . import hybrid_closure as hybrid,trim_collision as prior
from .historical_bridge_certificate import require


def insert(raw,retained,chosen):
    require(len(set(retained))==len(retained) and not set(retained)&set(chosen),'Disjoint restored identities')
    indices=sorted(set(retained)|set(chosen))
    require(all(0<=p<len(raw) for p in indices),'Raw identity bounds')
    return indices,''.join(raw[p]['value'] for p in indices)


def build(record,certificate,guard=lambda:None):
    guard();raw=certificate['raw_tokens'];retained=certificate['retained_raw_positions']
    require(record['geometry']==dict(outer=125,inner=19,overlap=12) and len(raw)==234,'Fixed case')
    require(record['chunks'][1]['drop']==12 and record['chunks'][1]['transformed_overlap_chars']==10,'Fixed excess')
    selected=[t['raw_position'] for t in raw if t['chunk']==1 and t['local'] in (10,11)]
    require(selected==[25,26] and ''.join(raw[p]['value'] for p in selected)=='0)','Fixed restored symbols')
    require([raw[p]['source'] for p in selected]==[[19,20],[20,21]],'External source images')
    key=lambda t:(t['value'],t['kind'],t['source'])
    require([key(t) for t in record['chunks'][0]['tokens'][-10:]]==[key(t) for t in record['chunks'][1]['tokens'][:10]],'Exact duplicate images')
    require(set(range(15,25)).isdisjoint(retained),'Duplicate images stay deleted')
    indices,word=insert(raw,retained,selected)
    direct=''.join(t['value'] for c in record['chunks'] for t in c['tokens'][10 if c['id']==1 else c['drop']:])
    require(word==direct,'Equivalent single-chunk drop correction')
    deleted=[p for p in range(len(raw)) if p not in indices]
    require(set(certificate['deleted_raw_positions'])-set(deleted)==set(selected),'Only two deletion changes')
    baseline=hybrid.describe(record['actual']);description=hybrid.describe(word)
    require(description['balance']['final']==baseline['balance']['final']-1,'Known net closing-parenthesis increment')
    return dict(restored_tokens=[raw[p] for p in selected],retained_raw_positions=indices,deleted_raw_positions=deleted,
        change=dict(chunk=1,drop_before=12,drop_after=10,source_overlap=[7,19],external_source=[19,21]),
        baseline_word=record['actual'],corrected_word=word,baseline_description=baseline,corrected_description=description,
        baseline_selected_status=[prior.status(raw,retained,x['raw_positions'],x['run']['word']) for x in certificate['occurrences']],
        corrected_selected_status=[prior.status(raw,indices,x['raw_positions'],x['run']['word']) for x in certificate['occurrences']])
