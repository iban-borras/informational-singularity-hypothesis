"""B6am: two-pass accounting and bounded join landmarks, no source I/O."""
from . import inventory_cut_context as cuts
from . import interiteration_lineages as core
from .historical_bridge_certificate import require,model_text
from .ordered_composition_source import SourceGraph


FIELDS=('chars','bits','ones')


class Engine:
    def __init__(self,store,rope=False):self.store,self.rope=store,rope
    def summary(self,node):return (self.store.nodes if self.rope else self.store.summaries)[node]
    def counts(self,node):return {k:getattr(self.summary(node),k) for k in FIELDS}
    def sub(self,node,a,b):return self.store.sub(node,a,b)
    def prune(self,node):
        result=self.store.prune(node)
        return result[0] if self.rope else result
    def text(self,node,limit):
        return self.store.expand(node,limit=limit) if self.rope else model_text(self.store,node,ceiling=limit)
    def descriptor(self,root,geometry,guard):
        return cuts.rope_descriptor(self.store,root,geometry,512) if self.rope else cuts.descriptor(self.store,root,geometry,512,guard)


def graph_engine(initial,guard=lambda:None):
    g=SourceGraph(guard);g.nodes=list(initial.nodes);g.summaries=list(initial.summaries)
    g.cats={d:i for i,(tag,d) in enumerate(g.nodes) if tag==core.graph.CONCAT}
    root,_=cuts.embedding(g,initial.root,0)
    return Engine(g),root


def rope_engine(initial,rope):
    node=core.graph_to_rope(initial,rope)
    root=rope.join([rope.literals['('],node,rope.literals['0'],rope.literals[')'],rope.literals['1']])
    return Engine(rope,True),root


def landmark(e,root,chunk,node,drop,output_start,mark):
    """Map a boundary or a straddling input leaf to its retained image."""
    a,b=chunk;p=mark['point']
    left=e.summary(e.sub(root,a,p));right=e.summary(e.sub(root,p,b))
    crosses=left.last=='(' and right.first==')' and left.tail+right.head>0
    support=[p-left.tail-1,p+right.head+1] if crosses else None
    anchor=support[0] if support else p
    q=e.summary(e.prune(e.sub(root,a,anchor))).chars
    width=int(crosses);kept=q>=drop
    if crosses:
        s=e.summary(e.sub(root,*support));expected=str(int(s.ones==s.bits))
        require(e.text(e.sub(node,q,q+1),1)==expected,'Join AND image')
    start=max(a,p-512);stop=min(b,p+512)
    return dict(label=mark['label'],input_point=p,chunk_chars=[a,b],kind='AND-token' if crosses else 'boundary',
        support=support,local_depth=left.delta,local_mask=cuts.mask(e.text(e.sub(root,start,stop),1024)),
        pruned_offset=q,drop=drop,retained=kept,
        output_chars=[output_start+q-drop,output_start+q-drop+width] if kept else None)


def pass_report(e,root,geometry,marks,guard=lambda:None,notify=lambda *a:None,forced=None):
    descriptor=e.descriptor(root,geometry,guard)
    schedule=descriptor['schedule'] if forced is None else forced
    require(schedule['input_chars']==e.summary(root).chars and schedule['geometry']==list(geometry),'Fixed dispatch domain')
    whole=e.counts(e.prune(root));parts=[];rows=[];images=[];offset=0;changed=False
    chunks=schedule['inner'];overlap=geometry[2]
    for i,(a,b,nonfirst) in enumerate(chunks):
        guard();source=e.sub(root,a,b);pruned=e.prune(source);before=e.counts(pruned)
        changed|=e.summary(source).chars!=before['chars']
        drop=overlap if nonfirst and before['chars']>overlap else 0
        removed=e.counts(e.sub(pruned,0,drop));kept=e.sub(pruned,drop,before['chars']);after=e.counts(kept)
        rows.append(dict(id=i,input_chars=[a,b],nonfirst=nonfirst,input=e.counts(source),pruned=before,removed=removed,
            retained=after,output_chars=[offset,offset+after['chars']]))
        for mark in marks:
            if a<=mark['point']<=b:images.append(dict(chunk=i,**landmark(e,root,(a,b),pruned,drop,offset,mark)))
        offset+=after['chars'];parts.append(kept)
        if (i+1)%64==0 or i+1==len(chunks):notify(i+1,len(chunks))
    following=e.store.join(parts);output=e.counts(following)
    sums={name:{k:sum(r[name][k] for r in rows) for k in FIELDS} for name in ('pruned','removed','retained')}
    require(output==sums['retained'],'Chunk accumulation')
    partition={k:sums['pruned'][k]-whole[k] for k in FIELDS}
    require(all(output[k]==whole[k]+partition[k]-sums['removed'][k] for k in FIELDS),'Mass accounting')
    report=dict(input=e.counts(root),output=output,had_changes=bool(changed),descriptor=descriptor,
        dispatch=schedule,forced_dispatch=forced is not None,whole_prune=whole,partition_contribution=partition,
        pretrim=sums['pruned'],removed=sums['removed'],chunks=rows,landmarks=images)
    return following,report


def next_marks(report):
    return [dict(label=r['label'],point=r['output_chars'][0]) for r in report['landmarks'] if r['retained']]


def bound_pass(report,saved):
    require(report['input']['chars']==saved['input_chars'] and report['had_changes']==saved['had_changes'] and
        all(report['output'][k]==saved['output_'+k] for k in FIELDS),'Saved factual pass binding')


def contrast(base,control,fixed):
    rows=[]
    for j,(a,b) in enumerate(zip(base,control),1):
        counts={part:{k:b[part][k]-a[part][k] for k in FIELDS}
            for part in ('input','output','whole_prune','partition_contribution','pretrim','removed')}
        require(all(counts['output'][k]==counts['whole_prune'][k]+counts['partition_contribution'][k]-counts['removed'][k] for k in FIELDS),'Contrast accounting')
        ca={r['point']:r for r in a['descriptor']['contexts']};cb={r['point']:r for r in b['descriptor']['contexts']}
        common=sorted(ca.keys()&cb.keys())
        chunk_pairs=[]
        for x,y in zip(a['chunks'],b['chunks']):
            if any(x[p]!=y[p] for p in ('pruned','removed','retained')):
                chunk_pairs.append(dict(id=x['id'],same_input_interval=x['input_chars']==y['input_chars'],
                    baseline_input=x['input_chars'],control_input=y['input_chars'],
                    delta_bits={p:y[p]['bits']-x[p]['bits'] for p in ('pruned','removed','retained')},
                    landmark_labels=sorted({r['label'] for c in (a,b) for r in c['landmarks'] if r['chunk']==x['id']})))
        rows.append(dict(pass_number=j,delta=counts,same_schedule=a['dispatch']==b['dispatch'],
            common_endpoints=len(common),baseline_only_endpoints=sorted(ca.keys()-cb.keys()),control_only_endpoints=sorted(cb.keys()-ca.keys()),
            changed_masks=[p for p in common if ca[p]['mask']!=cb[p]['mask']],
            changed_depths=[p for p in common if ca[p]['depth']!=cb[p]['depth']],
            changed_chunk_pairs=chunk_pairs,chunk_counts=[len(a['chunks']),len(b['chunks'])]))
    a,b=base[1],control[1]
    require(fixed['dispatch']==a['dispatch'],'Counterfactual dispatch identity')
    return dict(passes=rows,second_pass_fixed_dispatch_delta={k:fixed['output'][k]-a['output'][k] for k in FIELDS},
        second_pass_dispatch_selection_effect={k:b['output'][k]-fixed['output'][k] for k in FIELDS},
        fixed_dispatch_is_factual_alias=fixed['dispatch']==b['dispatch'])
