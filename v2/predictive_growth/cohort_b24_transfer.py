"""B6bx: B24 adapter using the existing explicit-budget independent reader."""
from .cohort_scale_transfer import extract
from .interiteration_lineages_binary import binary

from . import historical_cohort_feasibility as selection
from . import provenance_weight_permutation as laws

INDEPENDENT_BYTES = 128 << 20
require,Limit=selection.require,selection.Limit


def copies(raw,predecessor,n,guard=lambda:None):
    exact=selection.exact;arena=exact.Arena(guard);rows,ids,root=binary(raw,arena,INDEPENDENT_BYTES);word=ids[root];del rows,ids
    rows,ids,p=binary(predecessor,arena,INDEPENDENT_BYTES);previous=ids[p];del rows,ids
    require(arena.sums[previous][exact.N]==n and 2*n+5<=arena.sums[word][exact.N],'Bound archived predecessor length')
    intervals=[[0,n],[n+2,2*n+2]]
    for a,b in intervals:arena.equal(arena.sub(word,a,b),previous)
    def literal(text):return arena.join([arena.add(1 if c=='(' else 2) if c in '()' else arena.add(3,(1,int(c))) for c in text])
    arena.equal(arena.sub(word,n,n+2),literal('0('));arena.equal(arena.sub(word,2*n+2,2*n+5),literal('0)1'))
    return dict(status='exact-two-copies-of-archived-predecessor',predecessor_chars=n,intervals=intervals,arena_nodes=len(arena.nodes),
        split_pairs=len(arena.equal_pairs),anchor='retained compressed predecessor artifact; not a raw archived snapshot',
        complement_is_independent_information=False),arena,word


def certify(b,raw,predecessor,chosen,census,n):
    b.begin('Exact B24 copies against retained B23',2);copy,arena,word=copies(raw,predecessor,n,b.guard);b.progress(2,2);b.save('copy_certificate.json',copy)
    g=selection.cohort.codec.decode(raw,128<<20,b.guard);queries=list(chosen['source_interval_queries']);certs=[]
    for k,rows in enumerate(chosen['supports']):
        b.begin(f'Cohort {k+1}/2 complete-parent literal certificates',len(rows))
        cert=selection.cohort.certify(g,rows,census['T'],b.guard) if rows else dict(status='empty-support',slots=[],source_interval_queries=[],literal_P_calls=0,literal_context_bytes=0)
        certs.append(cert);queries.extend(cert['source_interval_queries']);b.save(f'cohort{k}_certificate.json',cert);b.progress(len(rows),len(rows))
        lookup={r['id']:r for r in rows}
        require(all(lookup[r['id']]==r for r in chosen['cohorts'][k]),'Every selected target certified')
        for r in rows:
            literal=arena.join([arena.add(1 if c=='(' else 2) if c in '()' else arena.add(3,(1,int(c))) for c in r['word']])
            arena.equal(arena.sub(word,r['source']['start'],r['source']['stop']),literal)
            require(selection.provenance(r['source'],r['context'],n)==r['provenance'],'Exact provenance classification')
        for link in chosen['mate_links'][k]:
            a,z=lookup[link['original']],lookup[link['mate']]
            require(a['provenance']['canonical_target']==z['provenance']['canonical_target']==link['canonical_target'] and
                a['provenance']['canonical_parent']==z['provenance']['canonical_parent'] and a['word']==z['word'] and
                a['context']['reach']==z['context']['reach'] and a['context']['termination']==z['context']['termination'],'Same protected mate context')
    b.begin('Independent exact directed interval summaries',len(queries))
    for i,q in enumerate(queries,1):
        s=arena.sums[arena.sub(word,q['start'],q['stop'])]
        require(all(q['summary'][field]==s[j] for j,field in enumerate(selection.exact.FIELDS)),'Independent source interval')
        b.progress(i,len(queries));b.guard()
    coverage=selection.describe(chosen);ready=all(c['complete'] and c['nondegenerate'] for c in coverage['cohorts'])
    if ready:b.save('cohorts.json',extract(chosen,certs,n))
    return dict(status='completed',verdict='positive-certificates-verified',eligible_for_laws=ready,coverage=coverage,
        support_sizes=[len(c) for c in chosen['supports']],literal_P_calls=sum(c['literal_P_calls'] for c in certs),
        literal_context_bytes=sum(c['literal_context_bytes'] for c in certs),checked_source_queries=len(queries),arena_nodes=len(arena.nodes),
        selector_independently_reimplemented=False,global_P_calls=0,new_H_calls=0,historical_interventions=0)
