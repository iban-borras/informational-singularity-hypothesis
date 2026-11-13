"""B6bw: source-specific adapter; frozen B6bu selection and B6bv laws unchanged."""
from collections import Counter
from . import historical_cohort_feasibility as selection
from . import provenance_weight_permutation as laws

require,Limit=selection.require,selection.Limit


def copies(raw,predecessor,n,guard=lambda:None):
    exact=selection.exact;arena=exact.Arena(guard);_,ids,root=exact.binary(raw,arena);word=ids[root]
    _,ids,p=exact.binary(predecessor,arena);previous=ids[p]
    require(arena.sums[previous][exact.N]==n and 2*n+5<=arena.sums[word][exact.N],'Bound archived predecessor length')
    intervals=[[0,n],[n+2,2*n+2]]
    for a,b in intervals:arena.equal(arena.sub(word,a,b),previous)
    def literal(text):return arena.join([arena.add(1 if c=='(' else 2) if c in '()' else arena.add(3,(1,int(c))) for c in text])
    arena.equal(arena.sub(word,n,n+2),literal('0('));arena.equal(arena.sub(word,2*n+2,2*n+5),literal('0)1'))
    return dict(status='exact-two-copies-of-archived-predecessor',predecessor_chars=n,intervals=intervals,arena_nodes=len(arena.nodes),
        split_pairs=len(arena.equal_pairs),anchor='retained compressed predecessor artifact; not a raw archived snapshot',
        complement_is_independent_information=False),arena,word


def extract(chosen,certificates,n):
    """Preserve selection; adapt only B22-specific coverage assertions, never outcomes."""
    require(len(chosen['cohorts'])==len(certificates)==2,'Two fixed cohorts');out=[]
    for k,(rows,cert) in enumerate(zip(chosen['cohorts'],certificates)):
        require(len(rows)==32 and cert['status']=='certified-original-cohort' and not cert['historical_exchange_executed'],'Complete original cohort')
        slots={s['id']:s for s in cert['slots']};require(len(slots)==len(cert['slots']),'Unique support IDs');sites=set();part=[]
        for i,r in enumerate(rows):
            require(r['id']==f'c{k}s{i:02d}' and r['stratum']==i and r['quarter']==i//8,'Same fixed spatial slot rule')
            s=slots[r['id']];f=s['features'];ctx=r['context'];blocks=s['blocks'];p=r['provenance']
            require(s['quarter']==r['quarter'] and f==r['features'] and s['reach']==ctx['reach'] and s['termination']==ctx['termination'] and s['stop_parent']==ctx['stop_parent'],'Bound selected certificate')
            require((f['rank'],f['bottom'],f['children'],f['child_ones'],f['value'],s['termination'])==(2,1,1,0,0,'subordinate'),'Same compatibility class')
            require(len(blocks)==2 and all(not set(v)-set('01') for v in blocks),'Whole ordered gap vectors')
            require(f['W']==1+sum(map(len,blocks)) and f['Z']==sum(v.count('1') for v in blocks),'Certified weights')
            require(type(s['reach']) is int and s['reach']>=0,'Finite nonnegative reach')
            require(selection.provenance(r['source'],ctx,n)==p and p['region'] in laws.REGIONS,'Global provenance')
            site=r['source']['start'],r['source']['stop'];require(site not in sites,'Distinct sites within each cohort');sites.add(site)
            part.append(dict(id=r['id'],stratum=i,quarter=i//8,region=p['region'],protected=p['protected'],canonical_target=p['canonical_target'],
                source=list(site),W=f['W'],Z=f['Z'],R=s['reach'],blocks=blocks))
        out.append(part)
    # Cross-cohort repeats, if any, are retained, not rejected or replaced.
    return out


def certify(b,raw,predecessor,chosen,census,n):
    b.begin('Exact B23 copies against retained B22',2);copy,arena,word=copies(raw,predecessor,n,b.guard);b.progress(2,2);b.save('copy_certificate.json',copy)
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
